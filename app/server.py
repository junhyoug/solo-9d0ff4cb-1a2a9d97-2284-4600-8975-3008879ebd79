"""Flask 操作页：批次录入、候选统计、试跑对照、发布、推理。"""

from __future__ import annotations

import numpy as np
from flask import Flask, jsonify, render_template, request

from .classifier import N_FEATURES
from .receipt import ReceiptError, canonicalize_vector
from .store import Store


def create_app() -> Flask:
    app = Flask(__name__)
    store = Store()
    app.config["STORE"] = store

    def error(message: str, status: int = 400):
        return jsonify({"ok": False, "error": message}), status

    def parse_vector(payload):
        """解析向量；等值写法（1/1.0/1e0）等价，非法值返回 (None, 错误响应)。"""
        vector = payload.get("vector")
        try:
            arr = np.asarray(canonicalize_vector(vector), dtype=float)
        except ReceiptError as exc:
            return None, error(str(exc))
        return arr, None

    @app.get("/")
    def index():
        return render_template("index.html", n_features=N_FEATURES)

    @app.get("/api/state")
    def get_state():
        return jsonify({"ok": True, "state": store.snapshot()})

    @app.post("/api/batches")
    def upsert_batch():
        payload = request.get_json(silent=True) or {}
        batch_id = str(payload.get("batch_id", "")).strip()
        if not batch_id:
            return error("batch_id 不能为空")
        rows = payload.get("rows")
        if not isinstance(rows, list) or not rows:
            return error("rows 必须是非空数组")
        try:
            arr = np.asarray(rows, dtype=float)
        except (TypeError, ValueError):
            return error("rows 中存在非数值项")
        if arr.ndim != 2 or arr.shape[1] != N_FEATURES:
            return error(f"每行必须恰好包含 {N_FEATURES} 个特征")
        try:
            stats, replaced = store.upsert_batch(batch_id, arr)
        except ValueError as exc:
            return error(str(exc))
        return jsonify(
            {
                "ok": True,
                "replaced": replaced,
                "batch": stats.to_json(),
                "state": store.snapshot(),
            }
        )

    @app.delete("/api/batches/<batch_id>")
    def delete_batch(batch_id: str):
        existed = store.delete_batch(batch_id)
        if not existed:
            return error(f"批次 {batch_id} 不存在", 404)
        return jsonify({"ok": True, "state": store.snapshot()})

    @app.get("/api/candidate")
    def get_candidate():
        mean, var, fingerprint = store.candidate()
        if fingerprint == "":
            return error("还没有批次，无候选统计量", 404)
        return jsonify(
            {
                "ok": True,
                "fingerprint": fingerprint,
                "mean": mean.tolist(),
                "variance": var.tolist(),
                "trial_valid": store.trial_valid(),
            }
        )

    @app.post("/api/trial")
    def run_trial():
        payload = request.get_json(silent=True) or {}
        arr, bad = parse_vector(payload)
        if bad is not None:
            return bad
        try:
            result = store.run_trial(arr)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "trial": result, "state": store.snapshot()})

    @app.post("/api/publish")
    def publish():
        try:
            result = store.publish()
        except RuntimeError as exc:
            # 发布失败：不改动现用统计量，返回 409 让操作页提示。
            return jsonify(
                {
                    "ok": False,
                    "error": str(exc),
                    "active_revision": store.active_revision,
                    "active_stats": store.classifier.stats_json(),
                }
            ), 409
        return jsonify({"ok": True, "publish": result, "state": store.snapshot()})

    @app.post("/api/infer")
    def infer():
        payload = request.get_json(silent=True) or {}
        arr, bad = parse_vector(payload)
        if bad is not None:
            return bad
        try:
            result, receipt = store.infer(arr)
        except ValueError as exc:
            return error(str(exc))
        # 服务端不保存输入与回执；回执随响应交给下载方自行保管。
        return jsonify({"ok": True, "inference": result, "receipt": receipt})

    @app.post("/api/recompute")
    def recompute():
        """值班员上传回执 + 现场保存的特征，按回执内嵌统计量复算并对照。"""
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return error("请求体必须是包含 receipt 与 vector 的 JSON 对象")
        receipt = payload.get("receipt")
        if receipt is None:
            return error("缺少 receipt（正式推理时下载的回执 JSON）")
        try:
            result = store.recompute(receipt, payload.get("vector"))
        except ReceiptError as exc:
            # 回执被改动或输入不符：拒绝复算，422 表示语义校验未通过。
            return error(str(exc), 422)
        except ValueError as exc:
            return error(str(exc))
        return jsonify({"ok": True, "recompute": result})

    return app


app = create_app()

if __name__ == "__main__":
    # 本地开发入口；容器内由 gunicorn 启动（单 worker 保证内存状态一致）。
    app.run(host="0.0.0.0", port=8000)
