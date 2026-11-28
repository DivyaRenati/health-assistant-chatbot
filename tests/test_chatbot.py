"""Unit tests for MedlinePlus parsing, emergency triage, and LangGraph workflow."""
from __future__ import annotations

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage

from health_assistant.graph import build_graph, detect_emergency
from health_assistant.medlineplus import HealthTopic, extract_search_terms, parse_medlineplus_xml

SAMPLE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<nlmSearchResult>
  <list num="1" start="0" per="1">
    <document rank="0" url="https://medlineplus.gov/migraine.html">
      <content name="title">Migraine</content>
      <content name="organizationName">National Library of Medicine</content>
      <content name="FullSummary">&lt;p&gt;Migraines cause throbbing &lt;b&gt;headache&lt;/b&gt; pain.&lt;/p&gt;</content>
    </document>
  </list>
</nlmSearchResult>
"""


def test_parse_medlineplus_xml_strips_html() -> None:
    topics = parse_medlineplus_xml(SAMPLE_XML)
    assert len(topics) == 1
    assert topics[0].title == "Migraine"
    assert topics[0].url == "https://medlineplus.gov/migraine.html"
    assert "<p>" not in topics[0].summary
    assert "throbbing headache pain." in topics[0].summary


def test_detect_emergency_flags_red_flags() -> None:
    assert "chest pain" in detect_emergency("I have severe chest pain and sweating")
    assert detect_emergency("I have a mild runny nose and sneezing") == []


def test_extract_search_terms_removes_filler_words() -> None:
    terms = extract_search_terms("I have a sore throat, mild fever, and body aches for two days")
    assert terms[:4] == ["sore", "throat", "fever", "body"]


def test_graph_routes_emergency_without_calling_llm() -> None:
    fake_llm = GenericFakeChatModel(messages=iter([AIMessage(content="should not be called")]))
    app = build_graph(fake_llm, retriever=lambda q: [])
    res = app.invoke(
        {"messages": [HumanMessage(content="Sudden chest pain and trouble breathing")]},
        config={"configurable": {"thread_id": "t-emergency"}},
    )
    assert res["is_emergency"] is True
    assert "URGENT MEDICAL WARNING" in res["messages"][-1].content
    assert "911" in res["messages"][-1].content


def test_graph_retrieves_and_generates_guidance() -> None:
    fake_llm = GenericFakeChatModel(
        messages=iter([AIMessage(content="Possible conditions: Migraine. Next steps: Rest and hydrate.")])
    )
    fake_topics = [
        HealthTopic(
            title="Migraine",
            url="https://medlineplus.gov/migraine.html",
            organization="NIH MedlinePlus",
            summary="Migraines cause throbbing headache pain.",
        )
    ]
    app = build_graph(fake_llm, retriever=lambda q: fake_topics)
    res = app.invoke(
        {"messages": [HumanMessage(content="Throbbing headache on one side with light sensitivity")]},
        config={"configurable": {"thread_id": "t-normal"}},
    )
    reply = res["messages"][-1].content
    assert res["is_emergency"] is False
    assert "Possible conditions: Migraine" in reply
    assert "https://medlineplus.gov/migraine.html" in reply
    assert "Disclaimer:" in reply
