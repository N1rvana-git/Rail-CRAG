"""Streamlit read-only demo for Rail-CRAG.

The UI is a pure HTTP client of the backend ``POST /chat`` endpoint.  It has
no local storage, graph, model or index imports; all answers, confidence
labels, sources and citation-check data come from the backend response.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui_client import (
    ChatResult,
    RailCragApiClient,
    UiError,
    resolve_backend_url,
)


def render_result(result: ChatResult) -> None:
    """Render one backend result without re-evaluating or inventing sources."""
    if not result.ok:
        message = (
            result.error.message
            if result.error is not None
            else "请求失败，请稍后重试。"
        )
        st.error(message)
        return

    confidence = result.confidence.upper() or "UNKNOWN"
    color = {"CORRECT": "green", "INCORRECT": "red"}.get(confidence, "orange")
    st.markdown(f"⚖️ 检索评估标签（不是答案置信度）: :{color}[**{confidence}**]")
    if result.confidence_meaning:
        st.caption(f"confidence_meaning: {result.confidence_meaning}")
    if result.answer_policy:
        st.caption(f"answer_policy: {result.answer_policy}")

    st.markdown(result.answer)

    if result.sources:
        st.write("📚 回答来源（[n] 与后端回答一一对应）")
        st.dataframe(
            pd.DataFrame(result.sources),
            use_container_width=True,
            hide_index=True,
        )
    passed = result.citation_check.get("passed")
    if isinstance(passed, bool):
        st.caption("引用校验: " + ("通过" if passed else "未通过"))
    if result.citation_check:
        with st.expander("引用校验详情（后端返回）"):
            st.json(result.citation_check)


def main() -> None:
    """Run the Streamlit page."""
    st.set_page_config(page_title="Rail-CRAG Agent", layout="wide")
    st.title("🚄 Rail-CRAG: 铁路标准智能问答")
    st.caption(
        "检索评估 + 受控拒答 + 混合检索；界面仅通过后端 API 读取回答与来源"
    )

    backend_url = resolve_backend_url()

    with st.sidebar:
        st.header("⚙️ 检索配置")
        mode = st.selectbox(
            "检索模式",
            options=["hybrid", "bm25", "vector"],
            index=0,
            help="hybrid = BM25 与向量检索经 RRF 融合",
        )
        rerank = st.checkbox("启用重排（Rerank）", value=True)
        st.caption("Top-K 由后端 RETRIEVER_K 配置，界面不会伪造检索结果。")
        st.divider()
        st.caption(
            "仅检索评估为 correct 时使用官方编号证据生成；证据不足或评估不确定时固定拒答，"
            "不调用知识提炼或联网纠错。"
        )
        st.caption("后端地址由环境变量 BACKEND_URL 配置；管理写入 token 不会发送到界面。")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("请输入关于铁路标准的问题..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("正在请求后端检索与生成..."):
                try:
                    with RailCragApiClient(backend_url) as client:
                        result = client.chat(prompt, mode=mode, rerank=rerank)
                except Exception:  # noqa: BLE001 - never surface stack/details in UI
                    result = ChatResult(
                        ok=False,
                        error=UiError(
                            "unexpected",
                            "界面暂时无法显示结果，请稍后重试。",
                        ),
                    )
            render_result(result)
            if result.ok:
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer}
                )


if __name__ == "__main__":
    main()
