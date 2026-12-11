"""Streamlit UI: Roman Urdu support ticket triage.

Run:  streamlit run app.py
Offline Naive Bayes; bundled training data is synthetic.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st  # noqa: E402

from roman_urdu_ticket_classifier.routing import CATEGORIES, CATEGORY_INFO  # noqa: E402
from roman_urdu_ticket_classifier.service import cached_metrics, classify_ticket  # noqa: E402

st.set_page_config(page_title="Roman Urdu Ticket Classifier", page_icon="🎫")
st.title("🎫 AI Roman Urdu Support Ticket Classifier")
st.caption(
    "Offline triage for Pakistani support inboxes: paste a Roman Urdu / "
    "English customer message and get its category, urgency, sentiment, "
    "language, team routing and a suggested first reply. Pure-Python "
    "Naive Bayes, no API keys. Bundled training data is synthetic."
)

EXAMPLES = [
    "mera order abhi tak nahi aya, 5 din ho gaye hain",
    "payment JazzCash se deduct ho gayi lekin order confirm nahi hua",
    "yeh teesri dafa hai, bohat gussa aa raha hai, manager se baat karao",
    "is shoes ki price kya hai aur COD available hai?",
    "OTP nahi aa raha, account login nahi ho raha",
]

example = st.selectbox("Try an example", [""] + EXAMPLES)
text = st.text_area("Customer message", value=example, height=110,
                    placeholder="e.g. paisay kat gaye lekin parcel nahi mila")

if st.button("Classify ticket", type="primary"):
    if not text.strip():
        st.warning("Pehle customer ka message likhein / paste karein.")
    else:
        result = classify_ticket(text)
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Category", result["category_label"])
        col2.metric("Confidence", f"{result['confidence']:.0%}")
        col3.metric("Urgency", result["urgency"]["level"].title())
        col4.metric("Route to", result["routing"]["team"])
        st.write(
            f"**Sentiment:** {result['sentiment']['label']} · "
            f"**Language:** {result['language']['label']} · "
            f"**SLA:** {result['routing']['sla_hours']}h"
        )
        if result["urgency"]["reasons"]:
            st.warning("Urgency reasons: " + "; ".join(result["urgency"]["reasons"]))
        st.subheader("Top categories")
        for item in result["top_categories"]:
            st.progress(item["probability"],
                        text=f"{item['category']} — {item['probability']:.1%}")
        keywords = ", ".join(k["token"] for k in result["explanation_keywords"])
        if keywords:
            st.write(f"**Explanation keywords:** {keywords}")
        st.subheader("Suggested first reply")
        st.info(result["suggested_reply"]["roman_urdu"])
        st.info(result["suggested_reply"]["english"])

with st.expander("Categories and routing"):
    for category in CATEGORIES:
        info = CATEGORY_INFO[category]
        st.write(f"**{category}** — {info['label']} → {info['team']} "
                 f"(SLA {info['sla_hours']}h). {info['description']}")

with st.expander("Held-out evaluation (synthetic dataset)"):
    metrics = cached_metrics()
    st.write(
        f"Accuracy **{metrics['accuracy']:.1%}**, macro F1 "
        f"**{metrics['macro_f1']:.3f}** on {metrics['test_rows']} held-out "
        f"tickets ({metrics['dataset_rows']} total). Synthetic data — "
        "retrain on real tickets for production."
    )
