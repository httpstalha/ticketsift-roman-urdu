"""Team routing and suggested first-reply templates per category."""

from __future__ import annotations

CATEGORIES: list[str] = [
    "billing_payment",
    "delivery_order",
    "technical_issue",
    "account_login",
    "refund_return",
    "product_inquiry",
    "complaint_escalation",
    "general",
]

CATEGORY_INFO: dict[str, dict[str, str]] = {
    "billing_payment": {
        "label": "Billing & Payment",
        "team": "Payments Team",
        "sla_hours": "4",
        "description": "Payment deducted, double charge, JazzCash/Easypaisa/card billing questions.",
    },
    "delivery_order": {
        "label": "Delivery & Order Tracking",
        "team": "Logistics Team",
        "sla_hours": "4",
        "description": "Order not delivered, courier delay, tracking, wrong address.",
    },
    "technical_issue": {
        "label": "Technical Issue",
        "team": "Technical Support",
        "sla_hours": "8",
        "description": "App/website errors, internet or service not working, bugs.",
    },
    "account_login": {
        "label": "Account & Login",
        "team": "Account Support",
        "sla_hours": "4",
        "description": "Login, password, OTP, blocked or locked account.",
    },
    "refund_return": {
        "label": "Refund & Return",
        "team": "Returns Team",
        "sla_hours": "24",
        "description": "Refund requests, product return or exchange.",
    },
    "product_inquiry": {
        "label": "Product Inquiry",
        "team": "Sales Team",
        "sla_hours": "12",
        "description": "Price, availability, features, sizes, colours before buying.",
    },
    "complaint_escalation": {
        "label": "Complaint & Escalation",
        "team": "Escalations Team",
        "sla_hours": "2",
        "description": "Angry customers, repeated failures, legal/manager demands.",
    },
    "general": {
        "label": "General",
        "team": "General Support",
        "sla_hours": "24",
        "description": "Timings, location, greetings and anything else.",
    },
}

# First-reply templates staff can send as-is or lightly edit.
REPLY_TEMPLATES: dict[str, dict[str, str]] = {
    "billing_payment": {
        "roman_urdu": "Assalamualaikum, payment ka masla note kar liya hai. Baraye meharbani apna order number aur payment screenshot bhej dein, hum foran check karke update dete hain.",
        "english": "Hello, we have noted your payment issue. Please share your order number and a payment screenshot so we can check and update you right away.",
    },
    "delivery_order": {
        "roman_urdu": "Assalamualaikum, takheer ke liye mazrat. Apna order number bhej dein, hum courier se abhi status confirm karke apko bata dete hain.",
        "english": "Hello, sorry for the delay. Please share your order number and we will confirm the courier status for you right away.",
    },
    "technical_issue": {
        "roman_urdu": "Assalamualaikum, technical masla note kar liya hai. Baraye meharbani error ka screenshot aur apna mobile model bhej dein taake hum jaldi hal kar saken.",
        "english": "Hello, we have noted the technical issue. Please share a screenshot of the error and your device model so we can resolve it quickly.",
    },
    "account_login": {
        "roman_urdu": "Assalamualaikum, account ka masla samajh gaya. Baraye meharbani apna registered mobile number bhej dein, hum OTP/login dobara check karke guide kar dete hain. Apna password kisi ke sath share na karen.",
        "english": "Hello, we understand the account issue. Please share your registered mobile number and we will guide you through the OTP/login steps. Never share your password with anyone.",
    },
    "refund_return": {
        "roman_urdu": "Assalamualaikum, refund/return ki request note kar li hai. Apna order number bhej dein, hum policy ke mutabiq process shuru karke timeline bata dete hain.",
        "english": "Hello, your refund/return request is noted. Please share your order number and we will start the process as per policy and confirm the timeline.",
    },
    "product_inquiry": {
        "roman_urdu": "Assalamualaikum, product mein dilchaspi ka shukriya. Price aur availability ki tafseel hum abhi bhej dete hain; koi size ya colour confirm karna ho to bata dein.",
        "english": "Hello, thank you for your interest. We will share the price and availability details right away; let us know if you want a specific size or colour confirmed.",
    },
    "complaint_escalation": {
        "roman_urdu": "Assalamualaikum, apko hone wali pareshani par dil se mazrat. Apka case senior team ko bhej diya hai, woh aaj hi apse rabta karke masla hal karenge.",
        "english": "Hello, we sincerely apologise for the trouble. Your case has been escalated to our senior team, who will contact you today to resolve it.",
    },
    "general": {
        "roman_urdu": "Assalamualaikum, rabta karne ka shukriya. Apna sawal tafseel se bata dein, hum jald jawab dete hain.",
        "english": "Hello, thank you for contacting us. Please share your question in detail and we will reply shortly.",
    },
}


def route(category: str, urgency_level: str = "low") -> dict:
    info = CATEGORY_INFO.get(category, CATEGORY_INFO["general"])
    team = info["team"]
    sla = int(info["sla_hours"])
    # Critical tickets jump the queue regardless of category.
    if urgency_level == "critical":
        team = "Escalations Team"
        sla = min(sla, 1)
    elif urgency_level == "high":
        sla = min(sla, 2)
    return {"team": team, "sla_hours": sla, "category_label": info["label"]}


def suggested_reply(category: str) -> dict:
    return dict(REPLY_TEMPLATES.get(category, REPLY_TEMPLATES["general"]))
