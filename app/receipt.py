"""推理回执与按回执复算。

设计约束（对应漏检投诉处置流程）：
- 正式推理不保存任何原始特征；回执也**不含任何原始输入值**，只保存输入的
  规范化哈希，使回执可以脱离现场长期保存而不泄露特征。
- 回执把「原结果（类别 + 各类距离）」「当时实际使用的校准统计量完整快照
  （mean/variance + 内容指纹 + 版本号）」「输入哈希」绑定在一起并加 HMAC。
  换版或服务重启后，即使版本号被另一组统计量复用，复算也只按回执内嵌的
  统计量快照进行，绝不按当前版本号取统计量。
- 数值等值写法（1、1.0、1e0、1.000）一律先解析为 float 再规范化，得到同样的
  输入哈希与复算输入。
- 回执被改动（HMAC 不符/结构损坏）或输入与原输入哈希不符时，拒绝复算。
- 复算是纯函数式的只读操作，不触碰现用统计量、不写任何状态，因此复算进行中
  正式推理仍可正常用现用统计量出结果。
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import time
import uuid

import numpy as np

from .classifier import CLASSIFIER_ALG, CLASS_NAMES, N_FEATURES, DefectClassifier

# 回执格式版本，格式本身发生不兼容变化时递增。
RECEIPT_FORMAT_VERSION = 1

# 演示用内置密钥；生产通过环境变量 RECEIPT_SIGNING_SECRET 注入托管密钥。
_DEFAULT_SECRET = "defect-calibrator-demo-receipt-secret-v1"


def _signing_secret() -> bytes:
    # 空字符串视为未配置，回落到演示默认值（避免 compose 透传空变量时误用空密钥）。
    return (os.environ.get("RECEIPT_SIGNING_SECRET") or _DEFAULT_SECRET).encode("utf-8")


class ReceiptError(ValueError):
    """回执无法通过校验或输入不匹配时抛出。"""


# ---------------- 规范化 ----------------
def canonicalize_vector(raw) -> list[float]:
    """把外部输入解析成长度固定的有限 float 列表。

    - bool 显式拒绝（True/False 不是数值特征）；
    - 1、1.0、1e0、"1.0" 等等值写法解析为同一个 float；
    - NaN/Infinity 拒绝参与哈希与复算，避免等值判断失效。
    """
    if isinstance(raw, (str, bytes, dict)) or not hasattr(raw, "__iter__"):
        raise ReceiptError(f"输入必须是长度 {N_FEATURES} 的数组")
    raw = list(raw)
    if len(raw) != N_FEATURES:
        raise ReceiptError(f"输入必须恰好包含 {N_FEATURES} 个特征，收到 {len(raw)} 个")
    out: list[float] = []
    for item in raw:
        if isinstance(item, bool):
            raise ReceiptError("布尔值不是合法特征值")
        if isinstance(item, str):
            text = item.strip()
            if not text:
                raise ReceiptError("特征值不能为空")
            try:
                value = float(text)
            except ValueError as exc:
                raise ReceiptError(f"特征值 {item!r} 不是数值") from exc
        else:
            try:
                value = float(item)
            except (TypeError, ValueError) as exc:
                raise ReceiptError(f"特征值 {item!r} 不是数值") from exc
        if not math.isfinite(value):
            raise ReceiptError("特征值必须是有限数（不接受 NaN/Infinity）")
        out.append(value)
    return out


def canonical_float(x: float) -> str:
    """float 的确定性字符串形式（repr 最短往返表示）。"""
    return repr(float(x))


def canonical_vector_str(values: list[float]) -> str:
    return "[" + ",".join(canonical_float(v) for v in values) + "]"


def input_hash(values: list[float]) -> str:
    """对规范化后的输入求 SHA-256；等值写法得到同一哈希。"""
    digest = hashlib.sha256(canonical_vector_str(values).encode("ascii")).hexdigest()
    return digest


def stats_fingerprint(mean: np.ndarray, var: np.ndarray) -> str:
    """统计量内容指纹：只取决于逐元素数值，与版本号无关。

    版本号可能在换版/重启后被复用，因此复算绑定靠内容指纹而非版本号。
    """
    mean = np.asarray(mean, dtype=float)
    var = np.asarray(var, dtype=float)
    payload = (
        f"mean={canonical_vector_str(mean.tolist())}|"
        f"variance={canonical_vector_str(var.tolist())}"
    )
    return hashlib.sha256(payload.encode("ascii")).hexdigest()[:16]


def _canonical_json(obj) -> bytes:
    """排序键、无空格分隔的确定性 JSON，供签名使用。"""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


# ---------------- 回执生成 ----------------
def build_receipt(
    values: list[float],
    result: dict,
    mean: np.ndarray,
    var: np.ndarray,
    revision: int,
    source: str,
) -> dict:
    """由一次正式推理的输入/结果/当时统计量生成回执（不含原始输入值）。"""
    mean_list = np.asarray(mean, dtype=float).tolist()
    var_list = np.asarray(var, dtype=float).tolist()
    fingerprint = stats_fingerprint(mean_list, var_list)
    body = {
        "receipt_version": RECEIPT_FORMAT_VERSION,
        "receipt_id": uuid.uuid4().hex,
        "issued_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "algorithm": CLASSIFIER_ALG,
        "n_features": N_FEATURES,
        "input": {
            # 只有哈希，没有任何原始特征值（连规范化文本也不放）。
            "sha256": input_hash(values),
        },
        "stats_used": {
            "revision": int(revision),
            "source": source,
            "fingerprint": fingerprint,
            "mean": mean_list,
            "variance": var_list,
        },
        "result": {
            "label": result["label"],
            "distance": float(result["distance"]),
            "distances": {
                name: float(d) for name, d in result["distances"].items()
            },
        },
    }
    body["signature"] = hmac.new(
        _signing_secret(), _canonical_json(body), hashlib.sha256
    ).hexdigest()
    return body


# ---------------- 回执校验 ----------------
_REQUIRED_TOP = {
    "receipt_version", "receipt_id", "issued_at", "algorithm", "n_features",
    "input", "stats_used", "result", "signature",
}
_REQUIRED_INPUT = {"sha256"}
_REQUIRED_STATS = {"revision", "source", "fingerprint", "mean", "variance"}
_REQUIRED_RESULT = {"label", "distance", "distances"}


def verify_receipt(receipt) -> dict:
    """完整性与结构校验；任何改动/损坏都抛 ReceiptError。返回去掉签名的 body。"""
    if not isinstance(receipt, dict):
        raise ReceiptError("回执必须是 JSON 对象")
    missing = _REQUIRED_TOP - receipt.keys()
    extra = receipt.keys() - _REQUIRED_TOP
    if missing:
        raise ReceiptError(f"回执缺少字段：{sorted(missing)}")
    if extra:
        raise ReceiptError(f"回执存在未知字段：{sorted(extra)}")
    if receipt["receipt_version"] != RECEIPT_FORMAT_VERSION:
        raise ReceiptError(
            f"不支持的回执格式版本 {receipt['receipt_version']!r}"
        )
    signature = receipt["signature"]
    if not isinstance(signature, str):
        raise ReceiptError("回执签名缺失或类型错误")

    body = {k: v for k, v in receipt.items() if k != "signature"}
    expected = hmac.new(
        _signing_secret(), _canonical_json(body), hashlib.sha256
    ).hexdigest()
    # compare_digest 防时序侧信道；任何字节改动都会让签名失配。
    if not hmac.compare_digest(expected, signature):
        raise ReceiptError("回执签名校验失败：回执已被改动或密钥不一致")

    for section, required in (
        ("input", _REQUIRED_INPUT),
        ("stats_used", _REQUIRED_STATS),
        ("result", _REQUIRED_RESULT),
    ):
        if not isinstance(receipt[section], dict):
            raise ReceiptError(f"回执 {section} 段结构损坏")
        miss = required - receipt[section].keys()
        if miss:
            raise ReceiptError(f"回执 {section} 段缺少字段：{sorted(miss)}")

    if receipt["algorithm"] != CLASSIFIER_ALG:
        raise ReceiptError(
            f"回执算法 {receipt['algorithm']!r} 与当前分类器 {CLASSIFIER_ALG!r} 不一致"
        )
    if receipt["n_features"] != N_FEATURES:
        raise ReceiptError("回执特征数与当前分类器不一致")

    stats = receipt["stats_used"]
    if not isinstance(stats["mean"], list) or not isinstance(stats["variance"], list):
        raise ReceiptError("回执统计量结构损坏")
    if len(stats["mean"]) != N_FEATURES or len(stats["variance"]) != N_FEATURES:
        raise ReceiptError("回执统计量长度与特征数不符")
    try:
        mean = [float(v) for v in stats["mean"]]
        var = [float(v) for v in stats["variance"]]
    except (TypeError, ValueError) as exc:
        raise ReceiptError("回执统计量存在非数值项") from exc
    if not all(math.isfinite(v) for v in mean + var):
        raise ReceiptError("回执统计量含非有限值")
    # 内容指纹必须与内嵌统计量自洽，防止签名有效但统计量被“同构替换”的误用。
    if stats_fingerprint(mean, var) != stats["fingerprint"]:
        raise ReceiptError("回执统计量指纹与内嵌统计量不一致")

    result = receipt["result"]
    if result["label"] not in CLASS_NAMES:
        raise ReceiptError("回执原结果标签不是已知类别")
    if not isinstance(result["distances"], dict) or set(
        result["distances"].keys()
    ) != set(CLASS_NAMES):
        raise ReceiptError("回执原结果各类距离结构损坏")
    if not isinstance(receipt["input"]["sha256"], str):
        raise ReceiptError("回执输入段结构损坏")
    return body


# ---------------- 按回执复算 ----------------
def recompute_with_receipt(classifier: DefectClassifier, receipt, raw_vector) -> dict:
    """用回执内嵌统计量对现场回填的特征复算，并与原结果对照。

    全程不读取、不修改现用统计量，不保存输入；失败一律抛 ReceiptError。
    """
    body = verify_receipt(receipt)
    values = canonicalize_vector(raw_vector)

    digest = input_hash(values)
    if not hmac.compare_digest(digest, body["input"]["sha256"]):
        raise ReceiptError("回填特征与回执记录的输入不一致（输入哈希不符），拒绝复算")

    stats = body["stats_used"]
    mean = np.asarray(stats["mean"], dtype=float)
    var = np.asarray(stats["variance"], dtype=float)
    # 关键：直接用回执快照，忽略当前现用版本号，保证换版/重启/版本号复用后
    # 仍按原推理用过的统计量复算。
    recomputed = classifier.classify(values, mean, var)

    original = body["result"]
    label_match = recomputed["label"] == original["label"]
    distance_diffs = {
        name: abs(recomputed["distances"][name] - float(original["distances"][name]))
        for name in CLASS_NAMES
    }
    distance_match = max(distance_diffs.values()) <= 1e-9
    return {
        "receipt_id": body["receipt_id"],
        "stats_used": {
            "revision": stats["revision"],
            "source": stats["source"],
            "fingerprint": stats["fingerprint"],
        },
        "original": {
            "label": original["label"],
            "distance": float(original["distance"]),
            "distances": {
                name: float(d) for name, d in original["distances"].items()
            },
        },
        "recomputed": recomputed,
        "label_match": label_match,
        "distance_match": distance_match,
        "max_distance_diff": float(max(distance_diffs.values())),
        "consistent": bool(label_match and distance_match),
    }
