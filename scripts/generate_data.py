"""Generate the bundled synthetic labeled dataset (data/tickets.csv).

The dataset is SYNTHETIC: hand-written Roman Urdu / English template
sentences with slot filling (cities, amounts, products, channels),
modelled on the kind of messages Pakistani small businesses receive
on WhatsApp. It is a starting point for training and demos - replace
it with real, consented, anonymised tickets for production use.

Run:  python scripts/generate_data.py
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

SEED = 42
PER_CATEGORY = 36

CITIES = ["Lahore", "Karachi", "Islamabad", "Bahawalpur", "Faisalabad",
          "Multan", "Rawalpindi", "Peshawar", "Quetta", "Sialkot"]
PRODUCTS = ["shoes", "kurta", "mobile cover", "headphones", "watch",
            "bag", "jacket", "perfume", "charger", "sneakers"]
CHANNELS = ["JazzCash", "Easypaisa", "bank card", "COD", "Raast"]
AMOUNTS = ["500", "1200", "2500", "3400", "5000", "7500", "999", "15000"]
DAYS = ["2", "3", "4", "5", "7", "10"]

TEMPLATES: dict[str, list[str]] = {
    "billing_payment": [
        "mera payment {channel} se deduct ho gaya lekin order confirm nahi hua",
        "payment kat gayi hai {amount} rupay lekin receipt nahi mili",
        "double payment ho gayi hai ek hi order par do dafa paisay kat gaye",
        "{channel} se paisay bhej diye hain lekin payment pending show ho raha hai",
        "card se {amount} rupay charge ho gaye magar order place nahi hua",
        "bill mein extra charges aye hain yeh {amount} rupay kis cheez ke hain",
        "payment deduct ho gayi lekin website par unpaid likha aa raha hai",
        "mera paisa kat gaya aur transaction fail ho gaya paisay kab wapas ayenge account mein",
        "invoice par total galat hai discount apply nahi hua billing check karo",
        "I was charged {amount} rupees twice for the same order please check billing",
        "payment through {channel} failed but money was deducted from my account",
        "mera {channel} account se amount kat gaya lekin confirmation message nahi aya",
        "online payment kar di hai phir bhi COD wala amount manga ja raha hai",
        "bill zyada aya hai is month pehle se {amount} rupay extra kyun",
        "payment karne par error aya lekin paisay account se nikal gaye",
        "receipt bhej dein payment ho chuki hai {channel} se",
    ],
    "delivery_order": [
        "mera order abhi tak nahi aya {days} din ho gaye hain",
        "order kab deliver hoga {city} mein tracking number bhi nahi mila",
        "courier wala keh raha hai parcel wapas chala gaya delivery kyun nahi hui",
        "parcel {city} pohanch gaya lekin mere ghar deliver nahi hua",
        "delivery boy ne call nahi ki aur order undelivered mark kar diya",
        "mera parcel late hai {days} din se wait kar raha hoon kab ayega",
        "tracking par out for delivery likha hai lekin parcel mila nahi",
        "galat address par delivery ho gayi mera order kisi aur ko de diya",
        "order status shipped show ho raha hai lekin courier tracking update nahi",
        "where is my order it has been {days} days and still not delivered",
        "my parcel is stuck in {city} warehouse please check delivery status",
        "delivery charges kitne hain aur {city} tak kitne din lagenge",
        "rider keh raha hai address nahi mila dobara delivery kab hogi",
        "order confirm ho gaya tha lekin abhi tak dispatch nahi hua",
        "parcel damage ho kar aya hai box phata hua tha delivery ke waqt",
        "mera order {city} ke liye tha lekin tracking kisi aur sheher ki hai",
    ],
    "technical_issue": [
        "app open nahi ho rahi bar bar crash ho jati hai",
        "website par error aa raha hai page load nahi hota",
        "internet bohat slow hai speed check karo connection bar bar disconnect hota hai",
        "app update ke baad kuch bhi kaam nahi kar raha screen blank hai",
        "checkout par ja kar website hang ho jati hai order complete nahi hota",
        "bijli ka meter reading galat aa rahi hai app mein units zyada show ho rahe",
        "mera internet package khatam ho gaya lekin data use hi nahi kiya",
        "app mein photo upload nahi ho rahi error 500 aa raha hai",
        "website ka search kaam nahi kar raha product show nahi hote",
        "the app keeps crashing whenever I open the orders page",
        "your website is down since morning nothing is loading",
        "signal nahi aa rahe mobile par network issue hai {city} mein",
        "software update ke baad device garam ho raha hai aur battery jaldi khatam",
        "payment page par button click nahi hota technical masla hai",
        "dashboard par data show nahi ho raha graph blank hai",
        "video call bar bar cut jati hai internet speed bohat kam hai",
    ],
    "account_login": [
        "mera account login nahi ho raha password galat bata raha hai",
        "OTP nahi aa raha mobile number par login kaise karoon",
        "password bhool gaya hoon reset link email par nahi aya",
        "account block ho gaya hai login karne par error ata hai",
        "mera number change ho gaya hai purana account naye number par kaise laun",
        "login karte hi logout ho jata hai session expire ho raha hai",
        "email verify nahi ho rahi verification code nahi mila",
        "account locked show ho raha hai kitni der mein unlock hoga",
        "doosra mobile liya hai account wahan login nahi ho raha",
        "I cannot login to my account the password reset email never arrives",
        "my account is locked after too many wrong password attempts",
        "OTP code expire ho jata hai anay se pehle hi dobara bhejo",
        "username change karna hai account settings mein option nahi mil raha",
        "mera account kisi aur ne use kiya hai password change karna hai foran",
        "sign up karte waqt number already registered bata raha hai",
        "profile photo aur naam update nahi ho raha account mein",
    ],
    "refund_return": [
        "mujhe refund chahiye product wapas karna hai paisay wapas karo",
        "galat size aya hai exchange karna hai ya refund de dein",
        "product kharab nikla return ka process batao paisay kab milenge",
        "order cancel kar diya tha refund abhi tak nahi aya {days} din ho gaye",
        "return pickup kab hoga courier wala aya nahi abhi tak",
        "mujhe yeh {product} pasand nahi aya wapas karke refund chahiye",
        "refund {channel} par bhejna tha lekin abhi tak receive nahi hua",
        "damaged product mila hai replacement ya refund mein se ek kar dein",
        "return policy kya hai kitne din ke andar wapas kar sakte hain",
        "I want to return this {product} and get a full refund please",
        "my refund of {amount} rupees is still pending since last week",
        "exchange mein doosra colour bhej dein yeh wala return kar raha hoon",
        "paisay wapas account mein kab ayenge refund approve ho gaya tha",
        "product use hi nahi kiya seal band hai return ho jayega kya",
        "refund amount kam aya hai {amount} rupay kat liye gaye kyun",
        "return ka label bhej dein parcel wapas bhejna hai",
    ],
    "product_inquiry": [
        "is {product} ki price kya hai aur delivery charges kitne hain",
        "kya yeh {product} stock mein available hai {city} mein mil jayega",
        "is product ke colours kaun kaun se hain size chart bhej dein",
        "warranty kitni hai is {product} ki aur guarantee card milega",
        "bulk order par discount milega {amount} pieces chahiye hain",
        "yeh wala model naya hai ya purana features bata dein tafseel se",
        "COD available hai kya aur advance payment kitni karni hogi",
        "is {product} ka material kya hai quality kaisi hai",
        "doosri branch par yeh item mil jayega {city} wali par",
        "what is the price of this {product} and is it available in black",
        "do you have this in large size and what are the delivery charges",
        "offer kab tak hai sale price par mil jayega kal order karoon to",
        "gift packing ho jati hai kya extra charges kitne hain",
        "is ki battery timing kitni hai aur charging time kya hai",
        "wholesale rate bata dein shop ke liye maal chahiye",
        "original hai ya copy hai brand ki warranty milegi",
    ],
    "complaint_escalation": [
        "yeh teesri dafa hai mera masla hal nahi hua bohat gussa aa raha hai",
        "aap log fraud kar rahe ho paisay le liye aur jawab bhi nahi dete",
        "manager se baat karao staff badtameezi kar raha hai shikayat karni hai",
        "bar bar call kar raha hoon koi jawab nahi de raha tang aa gaya hoon",
        "agar aaj masla hal na hua to consumer court jaonga legal action loonga",
        "bohat bura experience hai service ghatiya hai dobara kabhi order nahi karoon ga",
        "aap ki team ne jhoot bola tha delivery ka wada karke mukar gaye",
        "this is the third time I am complaining nobody is resolving my issue",
        "I am extremely angry your staff misbehaved with me escalate this now",
        "shikayat darj karni hai supervisor ka number do foran",
        "dhoka diya hai aap ne kharab cheez bhej kar paisay bhi nahi de rahe",
        "har dafa yehi hota hai aap logon ki service bekar hai naraz hoon",
        "social media par post karoon ga agar masla hal na hua aaj hi",
        "itne din se pareshan kar rakha hai koi sunwai nahi ho rahi",
        "aap ka banda ghar aa kar badtameezi kar gaya complaint note karo",
        "mayus ho gaya hoon itni buri service kahin nahi dekhi",
    ],
    "general": [
        "assalamualaikum aap ki shop ke timings kya hain",
        "aap ka office kahan hai {city} mein address bata dein",
        "kya aap sunday ko open hote hain chutti kis din hoti hai",
        "rabta number kya hai call par baat karni hai",
        "shukriya aap ki service bohat achi lagi khush hoon",
        "aap logon ka kaam bohat acha hai doston ko bhi bata diya hai",
        "general maloomat chahiye aap ki company kab se kaam kar rahi hai",
        "kya aap franchise dete hain maloomat bhej dein",
        "hello I just wanted to say thank you for the great service",
        "what are your working hours and where is your office located",
        "aap ke page par jo post thi us ke baray mein poochna tha",
        "kya aap home service dete hain {city} ke andar",
        "meharbani hogi agar aap apna catalogue bhej dein dekhna hai",
        "aap ki team se milna hai appointment kaise milegi",
        "bohat shukriya masla hal ho gaya hai sab theek hai ab",
        "salam bhai ek choti si maloomat chahiye thi waqt mile to bata dein",
    ],
}

PREFIXES = ["", "", "Assalamualaikum, ", "Salam, ", "Hello, ", "Bhai, ", "Sir, "]
SUFFIXES = ["", "", " please bata dein", " jaldi jawab dein", " shukriya",
            " please help", ""]


def generate(per_category: int = PER_CATEGORY, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    rows: list[dict] = []
    for category, templates in TEMPLATES.items():
        seen: set[str] = set()
        attempts = 0
        while len(seen) < per_category and attempts < per_category * 50:
            attempts += 1
            template = rng.choice(templates)
            text = template.format(
                city=rng.choice(CITIES), product=rng.choice(PRODUCTS),
                channel=rng.choice(CHANNELS), amount=rng.choice(AMOUNTS),
                days=rng.choice(DAYS),
            )
            text = rng.choice(PREFIXES) + text + rng.choice(SUFFIXES)
            text = text.strip()
            if text in seen:
                continue
            seen.add(text)
            rows.append({"text": text, "category": category})
    rng.shuffle(rows)
    return rows


def main() -> None:
    rows = generate()
    out = Path(__file__).resolve().parents[1] / "data" / "tickets.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["text", "category"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
