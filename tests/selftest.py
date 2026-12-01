"""交付前自测：合并等价性 + 完整 HTTP 工作流。

用法（在仓库根目录）：
    python -I tests/selftest.py

覆盖：
  A. 统计层：不等长批次的 Welford+Chan 合并 == 拼接后一次 np.mean/np.var；
     同批号替换后的候选 == 新数据一次计算。
  B. HTTP：分批录入、重传替换、试跑对照、批次变化后旧试跑发布被拒、
     无试跑发布被拒、发布成功后推理整组使用新统计量、发布失败保留现用量。
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from app.classifier import N_FEATURES  # noqa: E402
from app.stats import candidate_from_batches, stats_from_rows  # noqa: E402

PASS = 0
FAIL = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}")
    else:
        FAIL += 1
        print(f"  [FAIL] {name} {detail}")


def reference(rows_list: list[np.ndarray]):
    all_rows = np.vstack(rows_list)
    return all_rows.mean(axis=0), all_rows.var(axis=0)  # ddof=0 总体方差


# ---------------- A. 纯统计层 ----------------
def test_statistics() -> dict[str, np.ndarray]:
    print("A. 统计层：不等长批次合并 / 替换")
    rng = np.random.default_rng(7)
    # 刻意不等长：13 / 29 / 7 / 41 行，再混入负偏移，覆盖不同量级。
    b1 = rng.normal(0.0, 1.0, size=(13, N_FEATURES))
    b2 = rng.normal(2.5, 0.8, size=(29, N_FEATURES))
    b3 = rng.normal(-1.7, 1.4, size=(7, N_FEATURES))
    batches = [stats_from_rows("b1", b1), stats_from_rows("b2", b2),
               stats_from_rows("b3", b3)]
    mean, var = candidate_from_batches(batches)
    ref_mean, ref_var = reference([b1, b2, b3])
    check("三批不等长合并均值 == 一次计算", np.allclose(mean, ref_mean, rtol=1e-12),
          f"max diff {np.abs(mean-ref_mean).max():.3e}")
    check("三批不等长合并总体方差 == 一次计算", np.allclose(var, ref_var, rtol=1e-10),
          f"max diff {np.abs(var-ref_var).max():.3e}")

    # 单批退化情况
    one = candidate_from_batches([batches[0]])
    check("单批候选 == 该批自身统计",
          np.allclose(one[0], b1.mean(axis=0)) and np.allclose(one[1], b1.var(axis=0)))

    # 替换：b2 换成另一批长度不同的数据
    b2_new = rng.normal(0.9, 1.1, size=(18, N_FEATURES))
    replaced = [batches[0], stats_from_rows("b2", b2_new), batches[2]]
    mean2, var2 = candidate_from_batches(replaced)
    ref_mean2, ref_var2 = reference([b1, b2_new, b3])
    check("替换 b2 后均值 == 新拼接一次计算", np.allclose(mean2, ref_mean2, rtol=1e-12))
    check("替换 b2 后方差 == 新拼接一次计算", np.allclose(var2, ref_var2, rtol=1e-10))

    # 再加入第四批，验证增量合并依然等价
    b4 = rng.normal(4.0, 0.3, size=(41, N_FEATURES))
    mean3, var3 = candidate_from_batches(replaced + [stats_from_rows("b4", b4)])
    ref_mean3, ref_var3 = reference([b1, b2_new, b3, b4])
    check("追加第四批后仍等价",
          np.allclose(mean3, ref_mean3, rtol=1e-12) and np.allclose(var3, ref_var3, rtol=1e-10))
    return {"b1": b1, "b2": b2, "b3": b3, "b2_new": b2_new}


# ---------------- B. HTTP 端到端 ----------------
def http(method: str, url: str, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def wait_ready(base: str, proc) -> None:
    for _ in range(50):
        if proc.poll() is not None:
            raise RuntimeError(f"服务进程提前退出，code={proc.returncode}")
        try:
            urllib.request.urlopen(base + "/api/state", timeout=2)
            return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError("服务启动超时")


def test_http(data: dict[str, np.ndarray], base: str) -> dict:
    print("B. HTTP 端到端：录入 / 替换 / 试跑 / 发布 / 推理")
    status, payload = http("GET", base + "/api/state")
    check("初始状态 revision=0（内置基线）",
          status == 200 and payload["state"]["active_revision"] == 0)
    baseline_stats = payload["state"]["active_stats"]

    # 1. 无批次时发布应被拒绝，且现用量不变
    code, payload = http("POST", base + "/api/publish")
    check("无批次无试跑 → 发布拒绝 409", code == 409 and not payload["ok"])
    check("发布失败保留现用统计量",
          payload["active_stats"] == baseline_stats)

    # 2. 分批录入不等长批次
    for bid, key in (("B1", "b1"), ("B2", "b2"), ("B3", "b3")):
        code, payload = http("POST", base + "/api/batches",
                             {"batch_id": bid, "rows": data[key].tolist()})
        check(f"上传批次 {bid}（n={len(data[key])}）",
              code == 200 and payload["ok"] and payload["batch"]["n"] == len(data[key]))
        check(f"{bid} 首次上传 replaced=False", payload["replaced"] is False)

    # 3. 候选统计量 == 客户端拼接一次计算
    ref_mean, ref_var = reference([data["b1"], data["b2"], data["b3"]])
    code, payload = http("GET", base + "/api/candidate")
    check("候选均值与一次计算一致",
          np.allclose(payload["mean"], ref_mean, rtol=1e-12))
    check("候选总体方差与一次计算一致",
          np.allclose(payload["variance"], ref_var, rtol=1e-10))

    # 4. 特征数错误被拒
    bad_rows = np.zeros((3, N_FEATURES - 1)).tolist()
    code, payload = http("POST", base + "/api/batches",
                         {"batch_id": "BAD", "rows": bad_rows})
    check("特征数不符 → 400", code == 400 and not payload["ok"])

    # 5. 不试跑直接发布 → 拒绝
    code, payload = http("POST", base + "/api/publish")
    check("有批次但未试跑 → 发布拒绝 409", code == 409)
    check("拒绝后 revision 仍为 0", payload["active_revision"] == 0)

    # 6. 同一向量对照试跑
    vec = np.array([1.1, -0.4, 0.8, 2.2])
    code, payload = http("POST", base + "/api/trial", {"vector": vec.tolist()})
    check("试跑返回现用/候选两套结果",
          code == 200 and "active" in payload["trial"] and "candidate" in payload["trial"])
    check("试跑两分支使用同一向量",
          payload["trial"]["vector"] == vec.tolist())
    check("试跑后状态标记 trial_valid=true",
          payload["state"]["trial_valid"] is True)
    fp_before = payload["trial"]["fingerprint"]

    # 7. 批次一变（重传同批号替换），旧试跑失效
    code, payload = http("POST", base + "/api/batches",
                         {"batch_id": "B2", "rows": data["b2_new"].tolist()})
    check("重传 B2 → replaced=True", code == 200 and payload["replaced"] is True)
    check("替换后只剩 3 个批次且 B2 行数更新",
          len(payload["state"]["batches"]) == 3
          and next(b for b in payload["state"]["batches"] if b["batch_id"] == "B2")["n"]
          == len(data["b2_new"]))
    check("替换后 trial_valid=false（旧试跑作废）",
          payload["state"]["trial_valid"] is False)

    # 8. 用旧试跑发布 → 拒绝，现用量保留
    code, payload = http("POST", base + "/api/publish")
    check("旧试跑发布 → 409 拒绝", code == 409 and not payload["ok"])
    check("旧试跑拒绝后现用统计量仍是基线",
          payload["active_stats"] == baseline_stats
          and payload["active_revision"] == 0)

    # 9. 替换后的候选 == 新拼接一次计算
    ref_mean2, ref_var2 = reference([data["b1"], data["b2_new"], data["b3"]])
    code, payload = http("GET", base + "/api/candidate")
    check("替换后候选均值与一次计算一致",
          np.allclose(payload["mean"], ref_mean2, rtol=1e-12))
    check("替换后候选方差与一次计算一致",
          np.allclose(payload["variance"], ref_var2, rtol=1e-10))
    check("替换后指纹发生变化", payload["fingerprint"] != fp_before)

    # 10. 重新试跑 → 发布成功
    code, payload = http("POST", base + "/api/trial", {"vector": vec.tolist()})
    check("重新试跑成功", code == 200 and payload["state"]["trial_valid"] is True)
    code, payload = http("POST", base + "/api/publish")
    check("有效试跑 → 发布成功", code == 200 and payload["ok"])
    check("发布后 revision 递增到 1", payload["publish"]["revision"] == 1)
    check("发布的统计量等于候选",
          np.allclose(payload["publish"]["stats"]["mean"], ref_mean2)
          and np.allclose(payload["publish"]["stats"]["variance"], ref_var2))

    # 11. 推理整组使用新统计量：结果与分类器直接按新统计量算的一致
    code, payload = http("POST", base + "/api/infer", {"vector": vec.tolist()})
    check("推理返回 revision=1",
          code == 200 and payload["inference"]["revision"] == 1)
    check("推理响应附带回执", code == 200 and "receipt" in payload)
    receipt_v1 = payload["receipt"]
    check("回执不含任何原始特征值",
          all(str(v) not in json.dumps(receipt_v1, ensure_ascii=False)
              for v in vec.tolist()))
    check("回执内嵌的统计量即本次推理使用的统计量",
          receipt_v1["stats_used"]["revision"] == 1
          and np.allclose(receipt_v1["stats_used"]["mean"], ref_mean2)
          and np.allclose(receipt_v1["stats_used"]["variance"], ref_var2))
    check("回执输入哈希 == 规范化输入的本地哈希",
          receipt_v1["input"]["sha256"] == local_input_hash(vec.tolist()))

    # 独立复算：用发布后的统计量在进程外做同样的标准化最近质心分类
    from app.classifier import DefectClassifier
    clf = DefectClassifier()
    expected = clf.classify(vec, ref_mean2, ref_var2)
    check("推理标签与新统计量下的独立复算一致",
          payload["inference"]["label"] == expected["label"])
    check("推理距离与独立复算一致",
          np.isclose(payload["inference"]["distance"], expected["distance"]))

    # 12. 页面可访问
    with urllib.request.urlopen(base + "/", timeout=5) as resp:
        html = resp.read().decode("utf-8")
    check("操作页 200 且含标题", resp.status == 200 and "归一化校准" in html)
    return receipt_v1


# ---------------- C. 回执与复算（单元层） ----------------
def test_receipt_unit() -> None:
    print("C. 回执/复算单元层：等值写法、篡改、输入不符、统计量绑定")
    from app.receipt import (
        ReceiptError,
        build_receipt,
        canonicalize_vector,
        input_hash,
        recompute_with_receipt,
        stats_fingerprint,
        verify_receipt,
    )
    from app.classifier import DefectClassifier

    clf = DefectClassifier()
    mean0 = clf.active_mean
    var0 = clf.active_var
    vec = [1.0, -0.5, 2.25, 0.0]
    result = clf.classify(np.asarray(vec), mean0, var0)
    receipt = build_receipt(vec, result, mean0, var0, 0, "builtin-seed")

    # C1. 等值写法规范化后完全相等、哈希一致
    equivalents = [
        [1, -0.5, 2.25, 0],
        [1.0, -5e-1, 2.250, 0.0],
        ["1", "-0.5", "2.25", "0.0"],
        [1e0, -0.5000000000, 2.25, 0e0],
    ]
    base_hash = input_hash(canonicalize_vector(vec))
    check("1 与 1.0/1e0/字符串等等值写法规范化为同一向量",
          all(canonicalize_vector(v) == canonicalize_vector(vec) for v in equivalents))
    check("等值写法得到同一输入哈希",
          all(input_hash(canonicalize_vector(v)) == base_hash for v in equivalents))
    check("布尔值与 NaN/Infinity 被拒绝",
          _raises(ReceiptError, canonicalize_vector, [True, 1.0, 2.0, 3.0])
          and _raises(ReceiptError, canonicalize_vector, [1.0, float("nan"), 2.0, 3.0])
          and _raises(ReceiptError, canonicalize_vector, [1.0, float("inf"), 2.0, 3.0]))

    # C2. 回执不含原值，只含哈希
    serialized = json.dumps(receipt, ensure_ascii=False)
    check("回执中不出现任何原始特征值",
          all(repr(float(v)) not in serialized for v in vec))
    check("回执记录了输入哈希而非输入本身",
          receipt["input"]["sha256"] == base_hash
          and set(receipt["input"].keys()) == {"sha256"})

    # C3. 完整回执可通过校验并复算一致
    body = verify_receipt(receipt)
    check("完整回执通过校验", body["receipt_id"] == receipt["receipt_id"])
    rc = recompute_with_receipt(clf, receipt, [1, -0.5, 2.25, 0])
    check("等值写法回填 → 复算成功且与原结果一致",
          rc["consistent"] and rc["label_match"] and rc["distance_match"]
          and rc["recomputed"]["label"] == result["label"])

    # C4. 篡改回执任一字段 → 签名失败拒绝
    tampered = json.loads(json.dumps(receipt))
    tampered["result"]["label"] = "dent"
    check("篡改原结果标签 → 拒绝复算",
          _raises(ReceiptError, recompute_with_receipt, clf, tampered, vec))
    tampered2 = json.loads(json.dumps(receipt))
    tampered2["stats_used"]["mean"][0] += 0.1
    check("篡改内嵌统计量 → 拒绝复算",
          _raises(ReceiptError, recompute_with_receipt, clf, tampered2, vec))
    tampered3 = json.loads(json.dumps(receipt))
    tampered3["receipt_id"] = "x" * 32
    check("篡改回执元数据 → 拒绝复算",
          _raises(ReceiptError, recompute_with_receipt, clf, tampered3, vec))
    check("结构损坏（非对象/缺字段/多字段）→ 拒绝",
          _raises(ReceiptError, verify_receipt, "not-a-dict")
          and _raises(ReceiptError, verify_receipt, {})
          and _raises(ReceiptError, verify_receipt, {**receipt, "extra": 1}))

    # C5. 输入不符 → 哈希不符拒绝
    check("回填错误特征 → 拒绝复算",
          _raises(ReceiptError, recompute_with_receipt, clf, receipt,
                  [1.01, -0.5, 2.25, 0.0]))
    check("特征数不符 → 拒绝复算",
          _raises(ReceiptError, recompute_with_receipt, clf, receipt, [1.0, 2.0]))

    # C6. 换版后版本号被复用：复算仍按回执内嵌统计量
    other_mean = mean0 + np.array([1.0, 0.0, 0.0, 0.0])
    other_var = var0 * 1.5
    # 模拟“另一组统计量复用了相同版本号 0”：当前现用量已换、revision 仍叫 0。
    clf.publish(other_mean, other_var)
    check("内容指纹随统计量变化（不同统计量不同指纹）",
          stats_fingerprint(other_mean, other_var) != receipt["stats_used"]["fingerprint"])
    rc2 = recompute_with_receipt(clf, receipt, vec)
    check("版本号复用后仍按原统计量复算且与原结果一致",
          rc2["consistent"] and rc2["stats_used"]["fingerprint"]
          == receipt["stats_used"]["fingerprint"])
    # 用“当前现用量”直接算会得到不同距离，反证复算没有误用现用量
    current_result = clf.classify(np.asarray(vec), other_mean, other_var)
    check("现用统计量结果与回执原结果确实不同（反证未误用现用量）",
          not np.isclose(current_result["distance"], result["distance"]))
    clf.publish(mean0, var0)  # 还原，避免影响后续

    # C7. 跨密钥（模拟换密钥/外来回执）→ 拒绝
    os.environ["RECEIPT_SIGNING_SECRET"] = "a-different-secret"
    try:
        check("签名密钥不一致 → 拒绝复算",
              _raises(ReceiptError, recompute_with_receipt, clf, receipt, vec))
    finally:
        os.environ.pop("RECEIPT_SIGNING_SECRET", None)


def _raises(exc_type, fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return True
    except Exception:  # noqa: BLE001 - 断言的是“指定异常”，其它异常也算失败
        return False
    return False


def local_input_hash(vector) -> str:
    from app.receipt import canonicalize_vector, input_hash
    return input_hash(canonicalize_vector(vector))


# ---------------- D. HTTP 复算 / 重启 / 并行 ----------------
def http_raw(method: str, url: str, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def start_server(port: int):
    workdir = tempfile.mkdtemp(prefix="calib-selftest-")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.Popen(
        [sys.executable, "-I", "-m", "flask", "--app", "app.server",
         "run", "--port", str(port)],
        cwd=ROOT, env={**env, "FLASK_RUN_PORT": str(port)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc


def test_recompute_http(data: dict[str, np.ndarray], receipt_v1: dict,
                        vec: np.ndarray, base: str) -> None:
    print("D. HTTP 层：复算流程 / 篡改 / 输错特征 / 等值写法")

    # D1. 正常复算（等值写法 1 代替 1.0 等）
    equiv = [int(v) if float(v).is_integer() else v for v in vec.tolist()]
    code, payload = http("POST", base + "/api/recompute",
                         {"receipt": receipt_v1, "vector": equiv})
    check("等值写法回填 → 200 复算一致",
          code == 200 and payload["ok"] and payload["recompute"]["consistent"])
    check("复算结果各类距离与原结果逐项一致",
          payload["recompute"]["distance_match"]
          and payload["recompute"]["max_distance_diff"] <= 1e-9)
    check("复算使用的是回执内嵌统计量（revision=1 快照）",
          payload["recompute"]["stats_used"]["fingerprint"]
          == receipt_v1["stats_used"]["fingerprint"])

    # D2. 篡改回执 → 422 拒绝
    tampered = json.loads(json.dumps(receipt_v1))
    tampered["result"]["distance"] = 999.0
    code, payload = http("POST", base + "/api/recompute",
                         {"receipt": tampered, "vector": vec.tolist()})
    check("篡改回执 → 422 拒绝", code == 422 and not payload["ok"])

    # D3. 输错特征 → 422 拒绝
    wrong = vec.tolist()
    wrong[0] += 0.5
    code, payload = http("POST", base + "/api/recompute",
                         {"receipt": receipt_v1, "vector": wrong})
    check("输入与回执哈希不符 → 422 拒绝", code == 422 and not payload["ok"])

    # D4. 缺回执 / 坏 JSON 结构
    code, payload = http("POST", base + "/api/recompute",
                         {"vector": vec.tolist()})
    check("缺少 receipt → 400", code == 400 and not payload["ok"])
    code, payload = http("POST", base + "/api/recompute",
                         {"receipt": {"foo": 1}, "vector": vec.tolist()})
    check("回执结构损坏 → 422", code == 422 and not payload["ok"])
    code, _ = http_raw("POST", base + "/api/recompute", [1, 2, 3])
    check("请求体不是 JSON 对象 → 400（非 500）", code == 400)

    # D5. 推理不接受 NaN/布尔等坏输入
    code, payload = http("POST", base + "/api/infer",
                         {"vector": [1.0, True, 2.0, 3.0]})
    check("布尔特征 → 400 拒绝", code == 400 and not payload["ok"])
    code, payload = http("POST", base + "/api/infer",
                         {"vector": [1.0, 2.0, 3.0]})
    check("特征数不符 → 400 拒绝", code == 400 and not payload["ok"])


def test_restart_reuse(receipt_v1: dict, vec: np.ndarray) -> None:
    print("E. 换版 + 重启 + 版本号复用：旧回执仍按原统计量复算")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    proc = start_server(port)
    try:
        wait_ready(base, proc)
        # 重启后内存状态回到内置基线 revision=0；录入一批与回执不同的统计量并发布，
        # 制造“另一组统计量”。随后再把版本号手动压回回执所用的版本号 1，
        # 模拟版本号被复用（重启后计数器重新从小号开始）。
        rng = np.random.default_rng(101)
        rows = rng.normal(5.0, 0.4, size=(20, N_FEATURES)).tolist()
        code, _ = http("POST", base + "/api/batches",
                       {"batch_id": "after-restart", "rows": rows})
        assert code == 200
        code, _ = http("POST", base + "/api/trial",
                       {"vector": vec.tolist()})
        assert code == 200
        code, payload = http("POST", base + "/api/publish")
        check("重启后录入新批并发布成功（revision 重新计为 1）",
              code == 200 and payload["publish"]["revision"] == 1)
        code, state = http("GET", base + "/api/state")
        reused_stats = state["state"]["active_stats"]
        check("复用的版本号 1 下统计量已与回执快照不同",
              not np.allclose(reused_stats["mean"],
                              receipt_v1["stats_used"]["mean"]))

        # 用旧回执复算：必须仍按回执内嵌的旧统计量，且与原结果一致
        code, payload = http("POST", base + "/api/recompute",
                             {"receipt": receipt_v1, "vector": vec.tolist()})
        check("版本号被复用后旧回执复算仍一致",
              code == 200 and payload["recompute"]["consistent"]
              and payload["recompute"]["stats_used"]["fingerprint"]
              == receipt_v1["stats_used"]["fingerprint"])

        # 对照：同样输入用当前现用统计量推理，结果应与回执原结果不同
        code, payload = http("POST", base + "/api/infer",
                             {"vector": vec.tolist()})
        check("现用统计量下推理结果确实不同于回执原结果（反证绑定有效）",
              payload["inference"]["distance"]
              != receipt_v1["result"]["distance"]
              and abs(payload["inference"]["distance"]
                      - receipt_v1["result"]["distance"]) > 1e-6)
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def test_parallel(base: str, vec: np.ndarray) -> None:
    print("F. 并行：复算进行中正式推理不受阻塞")
    import concurrent.futures

    def infer_one(i):
        code, payload = http(
            "POST", base + "/api/infer",
            {"vector": (vec + i * 0.001).tolist()})
        return code, payload

    def recompute_one(i):
        # 交替使用正确/错误输入，验证并发下校验也稳定
        v = vec.tolist() if i % 2 == 0 else (vec + 9.0).tolist()
        return http("POST", base + "/api/recompute",
                    {"receipt": _receipt_for_parallel, "vector": v})

    # 先取一张当前现用统计量下的回执供复算使用
    code, payload = http("POST", base + "/api/infer",
                         {"vector": vec.tolist()})
    assert code == 200
    globals()["_receipt_for_parallel"] = payload["receipt"]

    n_infer, n_recompute = 24, 16
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        infer_futs = [pool.submit(infer_one, i) for i in range(n_infer)]
        recompute_futs = [pool.submit(recompute_one, i)
                          for i in range(n_recompute)]
        infer_results = [f.result() for f in infer_futs]
        recompute_results = [f.result() for f in recompute_futs]

    check("并行推理全部 200 且均附回执",
          all(code == 200 and p["ok"] and "receipt" in p
              for code, p in infer_results)
          and len(infer_results) == n_infer)
    check("并行复算：正确输入一致、错误输入 422，互不干扰",
          sum(1 for i, (code, p) in enumerate(recompute_results)
              if i % 2 == 0 and code == 200 and p["recompute"]["consistent"])
          == n_recompute // 2
          and sum(1 for i, (code, _) in enumerate(recompute_results)
                  if i % 2 == 1 and code == 422) == n_recompute // 2)
    # 并行结束后现用推理仍正常
    code, payload = http("POST", base + "/api/infer",
                         {"vector": vec.tolist()})
    check("并行结束后正式推理仍正常出结果", code == 200 and payload["ok"])


def main() -> int:
    data = test_statistics()
    test_receipt_unit()
    # HTTP 全流程（含发布后取回执）
    port = 0
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = start_server(port)
    base = f"http://127.0.0.1:{port}"
    receipt_v1 = None
    vec = np.array([1.1, -0.4, 0.8, 2.2])
    try:
        wait_ready(base, proc)
        receipt_v1 = test_http(data, base)
        test_recompute_http(data, receipt_v1, vec, base)
        test_parallel(base, vec)
    finally:
        proc.terminate()
        try:
            out = proc.communicate(timeout=10)[0]
        except subprocess.TimeoutExpired:
            proc.kill()
            out = proc.communicate()[0]
        if FAIL:
            print("---- 服务输出 ----")
            print(out)
    if receipt_v1 is not None:
        test_restart_reuse(receipt_v1, vec)
    print(f"\n结果：{PASS} 通过 / {FAIL} 失败")
    return 1 if FAIL else 0


if __name__ == "__main__":
    raise SystemExit(main())
