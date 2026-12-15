"""lexicon.py - aspect keywords and phrase lexicons (edit here to tune the rules)."""
aspect_keywords = {

    "battery": [
        "battery life", "battery backup", "battery drain",
        "battery drains", "battery", "drain", "draining",
        "backup", "battery dies", "battery dead",
        "battery problem", "battery issue", "stay charged",
        "hold a charge"
    ],

    "camera": [
        "camera quality", "camera", "photo quality",
        "photo", "picture quality", "picture",
        "video quality", "video", "selfie", "zoom", "flash"
    ],

    "display": [
        "display quality", "display", "screen quality",
        "screen", "brightness", "resolution",
        "touchscreen", "touch screen", "color", "colours"
    ],

    "performance": [
        "performance", "processor", "processing",
        "speed", "slow", "slow performance", "slow phone",
        "lag", "lagging", "sluggish", "freeze", "freezing",
        "hang", "hanging", "crash", "crashes", "crashed",
        "crashing", "power off", "randomly power off",
        "shut down", "shuts down", "shutdown",
        "restart", "restarts", "restarting",
        "reboot", "reboots"
    ],

    "audio": [
        "speaker quality", "speaker", "speakers",
        "sound quality", "sound", "audio", "volume",
        "microphone", "mic", "headphone", "headphones",
        "earphone", "earphones"
    ],

    "buttons": [
        "volume up button", "volume down button",
        "power button", "home button", "volume button",
        "button", "buttons"
    ],

    "charging_port": [
        "charging port", "charge port", "usb port",
        "micro usb", "charging", "charge", "charged"
    ],

    "build_quality": [
        "build quality", "build", "body", "design",
        "material", "plastic", "metal", "durability",
        "durable"
    ],

    "functionality": [
        "works", "work", "working", "works good",
        "works great", "works well", "does work",
        "does not work", "doesn't work",
        "stopped working", "still works",
        "functional", "functionality"
    ],

    "condition": [
        "condition", "physical condition",
        "good condition", "bad condition",
        "poor condition", "excellent condition",
        "like new", "new condition", "used condition"
    ],

    "language_settings": [
        "language", "languages", "change language",
        "language settings", "language option",
        "language options", "idiom"
    ]
}

for aspect in aspect_keywords:
    aspect_keywords[aspect] = sorted(
        aspect_keywords[aspect],
        key=len,
        reverse=True
    )

# Phrase-level sentiment lexicons
VERY_NEGATIVE = [
    "nothing but frustration",
    "very frustrating",
    "extremely frustrating",
    "worst phone",
    "worst product",
    "completely useless",
    "totally useless",
    "absolutely terrible",
    "absolutely horrible",
    "doesn't work at all",
    "does not work at all",
    "stopped working",
    "randomly crashes",
    "crashes randomly",
    "randomly crash",
    "randomly power off",
    "power off randomly",
    "randomly shuts down",
    "shuts down randomly"
]

NEGATIVE = [
    "bad battery",
    "poor battery",
    "poor battery life",
    "weak battery",
    "battery drains fast",
    "battery drains quickly",
    "drains fast",
    "drains quickly",
    "battery died",
    "battery dead",
    "short battery life",

    "takes time to charge",
    "takes long to charge",
    "charges slowly",
    "slow charging",
    "charging problem",
    "charging issue",
    "doesn't charge",
    "does not charge",
    "won't charge",
    "wouldn't charge",

    "bad condition",
    "poor condition",
    "terrible condition",
    "horrible condition",

    "bad camera",
    "poor camera",
    "bad performance",
    "poor performance",
    "bad display",
    "poor display",

    "not working",
    "does not work",
    "doesn't work",
    "broken",

    "can't change the language",
    "cant change the language",
    "cannot change the language",
    "can't change the idiom",
    "cant change the idiom",
    "cannot change the idiom"
]

POSITIVE = [
    "excellent battery",
    "great battery",
    "amazing battery",
    "long battery life",
    "excellent battery life",
    "great battery life",
    "good battery life",

    "good camera",
    "great camera",
    "excellent camera",
    "amazing camera",

    "good performance",
    "great performance",
    "excellent performance",

    "charges fast",
    "charges quickly",
    "fast charging",
    "quick charging",

    "good condition",
    "excellent condition",
    "like new",

    "works perfectly",
    "works great",
    "works well",
    "works good",
    "does work good",

    "very good",
    "excellent",
    "amazing",
    "fantastic",
    "wonderful",
    "perfect",
    "love it",
    "love this",
    "highly recommend"
]
