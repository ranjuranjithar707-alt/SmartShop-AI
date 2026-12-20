#!/usr/bin/env python3
"""Deterministically generate the SmartShop AI demo dataset.

Outputs:
    data/products.json  — 40 products across 6 categories with specs and tags
    data/reviews.json   — aspect-based review texts with ratings, dates, verified flags

The data is synthetic but internally consistent: every trust score, pros/cons
list and recommendation shown by the app is computed from these review records.
Run from the repository root:  python3 scripts/generate_data.py
"""

import datetime as dt
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from smartshop.aspects import ASPECTS  # noqa: E402

CATEGORIES = {
    "phones": "Smartphones",
    "laptops": "Laptops",
    "headphones": "Headphones",
    "smartwatches": "Smartwatches",
    "shoes": "Shoes",
    "home": "Smart Home",
}

CATEGORY_ALIASES = {
    "phones": ["phone", "smartphone", "mobile", "cell phone", "android phone", "handset"],
    "laptops": ["laptop", "notebook", "computer", "ultrabook", "chromebook"],
    "headphones": ["headphone", "headphones", "earbuds", "earphones", "audio", "headset", "cans"],
    "smartwatches": ["smartwatch", "watch", "fitness tracker", "smart watch", "wearable", "band"],
    "shoes": ["shoe", "shoes", "sneakers", "trainers", "footwear", "running shoes", "boots"],
    "home": ["smart home", "home appliance", "appliance", "vacuum", "air purifier", "coffee", "kitchen", "speaker", "air fryer"],
}


def _p(name, brand, category, price, icon, accent, tags, blurb, specs):
    return {
        "name": name,
        "brand": brand,
        "category": category,
        "price": price,
        "icon": icon,
        "accent": accent,
        "tags": [t.strip() for t in tags.split(",") if t.strip()],
        "description": blurb,
        "specs": specs,
    }


PRODUCTS = [
    # ---------------- Smartphones ----------------
    _p("Nova X3 5G", "Nova", "phones", 399, "📱", "#4f7cff",
       "5g, mid-range, camera, battery, fast-charging, oled, everyday, best value",
       "Balanced 5G mid-ranger with a bright OLED screen, a large battery and a 64 MP main camera that punches above its price.",
       {"Display": '6.5" OLED 90Hz', "Battery": "5000 mAh", "Camera": "64 MP main", "RAM": "8 GB", "Storage": "256 GB", "Charging": "45 W", "Weight": "195 g"}),
    _p("Nova X3 Pro", "Nova", "phones", 649, "📱", "#2f6bff",
       "5g, flagship, camera, battery, fast-charging, oled, ai, gaming, photography",
       "Flagship-feel performance with a 108 MP camera, 80 W fast charging and a 120 Hz OLED panel for gaming and photography.",
       {"Display": '6.7" OLED 120Hz', "Battery": "5000 mAh", "Camera": "108 MP main", "RAM": "12 GB", "Storage": "512 GB", "Charging": "80 W", "Weight": "205 g"}),
    _p("Aurora S24", "Lumina", "phones", 899, "📱", "#8b5cf6",
       "5g, flagship, camera, ai, oled, wireless-charging, photography, premium",
       "Lumina's premium flagship: a 200 MP camera system, AI photo editing and the brightest AMOLED display in the catalog.",
       {"Display": '6.8" AMOLED 120Hz', "Battery": "4900 mAh", "Camera": "200 MP main", "RAM": "16 GB", "Storage": "512 GB", "Charging": "65 W wireless", "Weight": "196 g"}),
    _p("Aurora S24 Lite", "Lumina", "phones", 449, "📱", "#7c5cff",
       "5g, battery, oled, camera, everyday, mid-range",
       "Lite version of the Aurora with the same OLED look, a reliable 50 MP camera and a battery that easily lasts a full day.",
       {"Display": '6.4" OLED', "Battery": "4600 mAh", "Camera": "50 MP main", "RAM": "8 GB", "Storage": "128 GB", "Charging": "33 W", "Weight": "178 g"}),
    _p("Pixelon 9", "Solix", "phones", 799, "📱", "#22c1a8",
       "5g, camera, ai, oled, compact, photography, premium",
       "Compact AI camera phone: 50 MP sensor, best-in-class night mode and a comfortable one-hand OLED body.",
       {"Display": '6.3" OLED 120Hz', "Battery": "4700 mAh", "Camera": "50 MP main", "RAM": "12 GB", "Storage": "256 GB", "Charging": "30 W", "Weight": "182 g"}),
    _p("Pixelon 9a", "Solix", "phones", 499, "📱", "#1eb39a",
       "5g, camera, budget, oled, photography, student",
       "Affordable camera-first phone with the same night-mode AI as the Pixelon 9 at a mid-range price.",
       {"Display": '6.1" OLED', "Battery": "4500 mAh", "Camera": "48 MP main", "RAM": "8 GB", "Storage": "128 GB", "Charging": "27 W", "Weight": "185 g"}),
    _p("Bolt M6", "Volt", "phones", 249, "📱", "#f59e0b",
       "budget, battery, gaming, 5g, student, best value",
       "Budget workhorse with a huge 6000 mAh battery and a big 6.6 inch screen for gaming and streaming all day.",
       {"Display": '6.6" LCD 90Hz', "Battery": "6000 mAh", "Camera": "50 MP main", "RAM": "6 GB", "Storage": "128 GB", "Charging": "18 W", "Weight": "210 g"}),
    _p("Vertex Fold", "Vertex", "phones", 1299, "📱", "#ef4444",
       "flagship, foldable, camera, oled, premium, multitasking, gaming",
       "Large foldable flagship with a tablet-sized inner display, a 50 MP camera and multitasking for work and gaming.",
       {"Display": '7.6" foldable OLED', "Battery": "4800 mAh", "Camera": "50 MP main", "RAM": "16 GB", "Storage": "512 GB", "Charging": "60 W", "Weight": "253 g"}),

    # ---------------- Laptops ----------------
    _p("AeroBook Air 13", "Lumina", "laptops", 1099, "💻", "#8b5cf6",
       "lightweight, battery, student, office, travel, premium, portable",
       "Featherweight 1.24 kg ultrabook with 18 hours of real battery life, perfect for travel, students and long work days.",
       {"Display": '13.6" 2560x1664', "CPU": "LumiCore M3", "RAM": "16 GB", "Storage": "512 GB SSD", "Battery": "18 h", "Weight": "1.24 kg"}),
    _p("AeroBook 14 Pro", "Lumina", "laptops", 1499, "💻", "#7c5cff",
       "performance, creator, display, premium, office, photo-editing, video-editing",
       "Pro-grade 14 inch ultrabook with a mini-LED display, 32 GB RAM and enough performance for photo and video editing.",
       {"Display": '14" mini-LED', "CPU": "LumiCore M3 Pro", "RAM": "32 GB", "Storage": "1 TB SSD", "Battery": "14 h", "Weight": "1.6 kg"}),
    _p("StudioBook 16", "Vertex", "laptops", 1899, "💻", "#ef4444",
       "creator, gaming, performance, display, video-editing, photo-editing, premium",
       "16 inch OLED creator laptop with a powerful GPU and 32 GB RAM for video editing, 3D work and high-end gaming.",
       {"Display": '16" OLED 120Hz', "CPU": "Vertex V9", "RAM": "32 GB", "Storage": "1 TB SSD", "GPU": "VX-4070", "Battery": "11 h", "Weight": "2.1 kg"}),
    _p("GameCore 15", "Volt", "laptops", 1299, "💻", "#f97316",
       "gaming, performance, display, keyboard, student, video-editing",
       "144 Hz gaming laptop with a dedicated GPU, snappy keyboard and cooling that stays quiet during long sessions.",
       {"Display": '15.6" 144Hz', "CPU": "Volt V7", "RAM": "16 GB", "Storage": "512 GB SSD", "GPU": "VX-4060", "Battery": "8 h", "Weight": "2.3 kg"}),
    _p("ClearNote 14", "Solix", "laptops", 899, "💻", "#22c1a8",
       "student, office, battery, lightweight, best value, portable",
       "Reliable 14 inch everyday laptop for students and office work with 13 hours of battery and a comfortable keyboard.",
       {"Display": '14" IPS', "CPU": "Solix S5", "RAM": "16 GB", "Storage": "512 GB SSD", "Battery": "13 h", "Weight": "1.4 kg"}),
    _p("ClearNote 15", "Solix", "laptops", 649, "💻", "#1eb39a",
       "budget, student, office, best value, everyday",
       "Affordable 15.6 inch laptop for study, spreadsheets and streaming, with a full-size keyboard and decent battery.",
       {"Display": '15.6" IPS', "CPU": "Solix S3", "RAM": "8 GB", "Storage": "256 GB SSD", "Battery": "12 h", "Weight": "1.7 kg"}),
    _p("RuggedEdge 14", "Terra", "laptops", 1199, "💻", "#0ea5e9",
       "business, durable, battery, keyboard, travel, office",
       "Business-rugged laptop with a spill-resistant keyboard, reinforced chassis and 16 hours of battery for travel.",
       {"Display": '14" IPS', "CPU": "Terra T7", "RAM": "16 GB", "Storage": "1 TB SSD", "Battery": "16 h", "Weight": "1.5 kg"}),

    # ---------------- Headphones ----------------
    _p("EchoWave 900 ANC", "Sonora", "headphones", 349, "🎧", "#4f7cff",
       "anc, wireless, sound, premium, travel, work, over-ear",
       "Premium active noise cancelling over-ear headphones with rich sound, 40 hours of playback and a plush headband.",
       {"Type": "Over-ear wireless", "Battery": "40 h", "Noise cancelling": "Adaptive ANC", "Drivers": "40 mm", "Weight": "250 g", "Codec": "aptX Adaptive"}),
    _p("EchoWave 700", "Sonora", "headphones", 199, "🎧", "#3b82f6",
       "wireless, sound, battery, travel, over-ear, best value",
       "Long-lasting 50 hour over-ear headphones with balanced sound and a light clamping force for all-day listening.",
       {"Type": "Over-ear wireless", "Battery": "50 h", "Noise cancelling": "Basic", "Drivers": "40 mm", "Weight": "260 g", "Codec": "AAC / SBC"}),
    _p("EchoBuds Pro", "Sonora", "headphones", 179, "🎧", "#6366f1",
       "earbuds, anc, sport, wireless, travel, running, water-resistant",
       "Compact ANC earbuds with a secure fit for the gym, wireless charging and 24 hours of total battery.",
       {"Type": "True wireless earbuds", "Battery": "6 h + 18 h", "Noise cancelling": "Hybrid ANC", "Weight": "5.2 g", "Water resistance": "IPX4", "Charging": "Wireless case"}),
    _p("BassPods 2", "Volt", "headphones", 59, "🎧", "#f59e0b",
       "earbuds, budget, wireless, sport, best value, running",
       "Cheap everyday earbuds with punchy bass, splash resistance and a pocketable charging case.",
       {"Type": "True wireless earbuds", "Battery": "5 h + 18 h", "Noise cancelling": "No", "Weight": "4.8 g", "Water resistance": "IPX5", "Charging": "USB-C"}),
    _p("StudioOne 50", "Vertex", "headphones", 249, "🎧", "#ef4444",
       "studio, wired, sound, comfort, over-ear, music-production",
       "Closed-back wired studio headphones with 50 mm drivers, a detachable cable and neutral, detailed sound.",
       {"Type": "Over-ear wired", "Battery": "—", "Noise cancelling": "Passive", "Drivers": "50 mm", "Weight": "320 g", "Cable": "Detachable 3 m"}),
    _p("CloudAir ANC", "Lumina", "headphones", 279, "🎧", "#8b5cf6",
       "anc, wireless, comfort, travel, work, over-ear, calls",
       "Lightweight ANC headphones with cloud-soft earcups, clear call microphones and 35 hours of battery.",
       {"Type": "Over-ear wireless", "Battery": "35 h", "Noise cancelling": "Hybrid ANC", "Drivers": "40 mm", "Weight": "245 g", "Codec": "LDAC"}),
    _p("FreeTone Open", "Solix", "headphones", 149, "🎧", "#22c1a8",
       "open-ear, sport, running, comfort, wireless, water-resistant",
       "Open-ear sport headphones that let you hear traffic while running, with a flexible and pressure-free fit.",
       {"Type": "Open-ear wireless", "Battery": "10 h", "Noise cancelling": "No", "Weight": "28 g", "Water resistance": "IPX5", "Charging": "USB-C"}),
    _p("PodLite Mini", "Volt", "headphones", 29, "🎧", "#fb923c",
       "budget, earbuds, wireless, everyday, best value, calls",
       "Ultra-affordable mini earbuds for calls and podcasts, with tap controls and a tiny charging case.",
       {"Type": "True wireless earbuds", "Battery": "4 h + 12 h", "Noise cancelling": "No", "Weight": "3.9 g", "Water resistance": "IPX4", "Charging": "USB-C"}),

    # ---------------- Smartwatches ----------------
    _p("PulseWatch 5", "Lumina", "smartwatches", 399, "⌚", "#8b5cf6",
       "health, gps, oled, waterproof, fitness, running, premium",
       "Flagship fitness smartwatch with dual-band GPS, 24/7 heart rate and SpO2 tracking and a 14 day battery.",
       {"Display": '1.9" AMOLED', "Battery": "14 days", "GPS": "Dual-band", "Water resistance": "5 ATM", "Sensors": "HR, SpO2, sleep", "Weight": "38 g"}),
    _p("PulseWatch SE", "Lumina", "smartwatches", 199, "⌚", "#7c5cff",
       "health, fitness, budget, gps, running, best value",
       "Everyday fitness watch with accurate GPS, heart rate zones and a week of battery for a mid-range price.",
       {"Display": '1.6" AMOLED', "Battery": "7 days", "GPS": "Built-in", "Water resistance": "IP68", "Sensors": "HR, sleep", "Weight": "34 g"}),
    _p("FitBand 8", "Volt", "smartwatches", 59, "⌚", "#f59e0b",
       "budget, fitness, battery, health, sleep, best value",
       "Slim budget fitness band that tracks steps, sleep and heart rate with a three week battery.",
       {"Display": '1.1" OLED', "Battery": "21 days", "GPS": "Phone GPS", "Water resistance": "5 ATM", "Sensors": "HR, sleep", "Weight": "24 g"}),
    _p("Chrono G2", "Vertex", "smartwatches", 299, "⌚", "#ef4444",
       "gps, sport, rugged, running, waterproof, hiking, fitness",
       "Rugged multisport GPS watch built for hiking and trail running with 10 ATM water resistance and 20 day battery.",
       {"Display": '1.4" AMOLED', "Battery": "20 days", "GPS": "Dual-band", "Water resistance": "10 ATM", "Sensors": "HR, barometer, compass", "Weight": "52 g"}),
    _p("CareWatch Lite", "Sonora", "smartwatches", 149, "⌚", "#4f7cff",
       "health, budget, sleep, fitness, calls, best value",
       "Comfortable health-focused watch with detailed sleep reports, call handling and 10 day battery.",
       {"Display": '1.5" AMOLED', "Battery": "10 days", "GPS": "Phone GPS", "Water resistance": "IP68", "Sensors": "HR, SpO2, sleep", "Weight": "32 g"}),

    # ---------------- Shoes ----------------
    _p("StrideRun Pro", "Stride", "shoes", 129, "👟", "#22c1a8",
       "running, cushioning, lightweight, sport, marathon, best value",
       "Lightweight daily running shoe with a springy high-cushion midsole and a breathable mesh upper.",
       {"Weight": "235 g", "Cushioning": "High", "Drop": "8 mm", "Upper": "Engineered mesh", "Use": "Road running", "Outsole": "Rubber"}),
    _p("StrideRun Daily", "Stride", "shoes", 89, "👟", "#1eb39a",
       "running, budget, cushioning, sport, everyday, best value",
       "Affordable everyday running shoe with soft cushioning for short runs and gym sessions.",
       {"Weight": "250 g", "Cushioning": "Medium", "Drop": "10 mm", "Upper": "Mesh", "Use": "Road running", "Outsole": "Rubber"}),
    _p("TrailBlazer GTX", "Terra", "shoes", 159, "👟", "#0ea5e9",
       "trail, waterproof, durable, hiking, running, grip",
       "Waterproof trail shoe with an aggressive grip outsole and a rock plate for hiking and muddy runs.",
       {"Weight": "320 g", "Cushioning": "Medium", "Drop": "6 mm", "Upper": "Waterproof membrane", "Use": "Trail / hiking", "Outsole": "Lugged rubber"}),
    _p("CloudStep Walker", "CloudStep", "shoes", 110, "👟", "#6366f1",
       "walking, comfort, everyday, work, cushioning, best value",
       "All-day walking shoe with a memory foam insole and a wide toe box for standing and commuting.",
       {"Weight": "280 g", "Cushioning": "High", "Drop": "8 mm", "Upper": "Knit", "Use": "Walking / work", "Outsole": "EVA + rubber"}),
    _p("CourtAce Tennis", "Stride", "shoes", 99, "👟", "#22c1a8",
       "tennis, sport, grip, durable, court, everyday",
       "Stable tennis shoe with a durable outsole for hard courts and lateral support for quick direction changes.",
       {"Weight": "310 g", "Cushioning": "Medium", "Drop": "9 mm", "Upper": "Synthetic mesh", "Use": "Court sports", "Outsole": "Herringbone rubber"}),
    _p("EcoWalk Knit", "Terra", "shoes", 79, "👟", "#10b981",
       "everyday, budget, comfort, eco, walking, best value",
       "Recycled-knit everyday sneaker with a flexible sole and soft heel collar for casual wear.",
       {"Weight": "240 g", "Cushioning": "Medium", "Drop": "8 mm", "Upper": "Recycled knit", "Use": "Casual walking", "Outsole": "Recycled rubber"}),

    # ---------------- Smart Home ----------------
    _p("PureAir 300", "Terra", "home", 189, "🌬️", "#0ea5e9",
       "air-purifier, smart-home, health, app, quiet, allergy",
       "HEPA air purifier for rooms up to 60 m² with a quiet night mode and app-based air quality tracking.",
       {"Type": "Air purifier", "Coverage": "60 m²", "Filter": "HEPA H13", "Noise": "24 dB", "Smart": "Wi-Fi app", "Power": "45 W"}),
    _p("BrewMaster One", "Vertex", "home", 149, "☕", "#ef4444",
       "kitchen, coffee, smart-home, timer, premium",
       "Programmable espresso machine with a 15 bar pump, milk frother and a timer for a fresh coffee every morning.",
       {"Type": "Espresso machine", "Pressure": "15 bar", "Tank": "1.5 L", "Smart": "Timer + app", "Power": "1450 W", "Weight": "4.2 kg"}),
    _p("RoboSweep S7", "Lumina", "home", 449, "🤖", "#8b5cf6",
       "smart-home, robot-vacuum, app, pet, quiet, best value",
       "LiDAR robot vacuum and mop with 6000 Pa suction, room mapping in the app and two hours of runtime for pet hair.",
       {"Type": "Robot vacuum + mop", "Suction": "6000 Pa", "Runtime": "120 min", "Navigation": "LiDAR map", "Smart": "Wi-Fi app", "Dustbin": "400 ml"}),
    _p("RoboSweep E4", "Lumina", "home", 249, "🤖", "#7c5cff",
       "budget, smart-home, robot-vacuum, app, pet",
       "Affordable robot vacuum with 3000 Pa suction, app scheduling and a slim body that fits under sofas.",
       {"Type": "Robot vacuum", "Suction": "3000 Pa", "Runtime": "90 min", "Navigation": "Gyro", "Smart": "Wi-Fi app", "Dustbin": "300 ml"}),
    _p("AeroFry 6L", "Vertex", "home", 129, "🍟", "#ef4444",
       "kitchen, budget, air-fryer, family, best value, cooking",
       "Family-size 6 litre air fryer with eight presets and a dishwasher-safe basket for oil-free cooking.",
       {"Type": "Air fryer", "Capacity": "6 L", "Power": "1700 W", "Presets": "8", "Basket": "Dishwasher safe", "Weight": "5.1 kg"}),
    _p("LumenVoice Mini", "Solix", "home", 59, "🔊", "#22c1a8",
       "smart-home, smart-speaker, music, app, budget, best value",
       "Compact smart speaker with a surprisingly loud 5 W driver, voice assistant support and multi-room audio.",
       {"Type": "Smart speaker", "Driver": "5 W", "Smart": "Voice + app", "Connectivity": "Wi-Fi / Bluetooth", "Microphones": "2 far-field", "Weight": "0.5 kg"}),
]

# ---------------------------------------------------------------- review text

OPENERS = {
    "pos": [
        "Really happy with this purchase.",
        "Exceeded my expectations.",
        "Been using it daily for a few weeks now.",
        "Honestly a great buy.",
        "Bought this after comparing several options.",
        "Second one I have owned and still impressed.",
        "Arrived quickly and works exactly as described.",
        "I did a lot of research before buying and it paid off.",
        "My first week with it has been excellent.",
        "Gifted this to my sister and she uses it every day.",
    ],
    "mid": [
        "It does the job, with a few trade-offs.",
        "Mixed feelings after a month of use.",
        "Decent but not perfect.",
        "It is okay for the price.",
        "Good in some ways, annoying in others.",
        "Works fine, though I expected a bit more.",
    ],
    "neg": [
        "Very disappointed with this purchase.",
        "Would not buy again.",
        "Not worth the money in my experience.",
        "Regret buying this.",
        "Had to contact support twice already.",
        "Returned it after two weeks.",
        "Expected far better quality.",
        "Waste of money for me.",
    ],
}

CLOSERS = {
    "pos": [
        "Would recommend it to friends.",
        "Would buy again without hesitation.",
        "Money well spent.",
        "Very happy overall.",
        "Great value for what you pay.",
        "Solid choice if this is the category you are shopping in.",
        "Still impressed weeks later.",
        "Highly recommended.",
    ],
    "mid": [
        "Fine if you get it on sale.",
        "Do your research before buying.",
        "Acceptable, but check the alternatives.",
        "Three stars feels fair.",
        "It is a compromise product.",
        "Not bad, not amazing.",
    ],
    "neg": [
        "Save your money.",
        "Would not recommend to anyone.",
        "Two stars is generous.",
        "I expected much more.",
        "Buy something else.",
        "Hope the next version fixes this.",
        "Not worth the price.",
    ],
}

ASPECT_PHRASES = {
    "phones": {
        "battery": {
            "pro": ["Battery easily lasts a full day with heavy use.", "Battery life is excellent, I charge it once a day.", "The battery holds up well and charging is fast."],
            "con": ["Battery drains way too fast by the afternoon.", "Battery life is weak, I need two charges a day.", "The battery overheats while charging."],
        },
        "camera": {
            "pro": ["The camera takes sharp, clear photos even at night.", "Photos from the main camera are crisp and colourful.", "Camera quality is impressive for this price."],
            "con": ["The camera is blurry indoors and noisy at night.", "Night photos are grainy and often out of focus.", "The camera app crashes when recording video."],
        },
        "display": {
            "pro": ["The display is bright and colours look great.", "The OLED screen is crisp with smooth scrolling.", "Screen brightness is good even outdoors."],
            "con": ["The display is dim outdoors and looks washed out.", "Screen brightness flickers at low levels.", "The display scratches very easily."],
        },
        "performance": {
            "pro": ["Performance is fast and smooth with several apps open.", "Very snappy in daily use and games run smoothly.", "The processor handles everything I throw at it."],
            "con": ["Performance is slow and laggy when multitasking.", "The phone overheats and games lag badly.", "It crashes randomly during video calls."],
        },
        "value": {
            "pro": ["Good value for money, hard to beat at this price.", "Worth every dollar, the price feels fair.", "Affordable considering the specs you get."],
            "con": ["Overpriced for what you actually get.", "Not worth the money at full price.", "Too expensive compared with the alternatives."],
        },
    },
    "laptops": {
        "performance": {
            "pro": ["Performance is fast, it handles multitasking without any lag.", "The processor is powerful enough for heavy workloads.", "Renders video quickly and stays responsive."],
            "con": ["Performance is slow once you open more than a few tabs.", "It overheats and throttles during rendering.", "The CPU lags badly under load."],
        },
        "battery": {
            "pro": ["Battery life is excellent, easily a full work day.", "I get many hours of battery on a single charge.", "Battery lasts through my whole shift and charges fast."],
            "con": ["Battery life is poor, barely copes with a short meeting.", "The battery drains fast even in sleep mode.", "It stopped charging after two months and overheats."],
        },
        "display": {
            "pro": ["The display is bright with great colours.", "The screen is sharp and colour accurate for editing.", "The OLED panel is gorgeous for films."],
            "con": ["The display is dim and colours look washed out.", "The screen flickers and hurts my eyes.", "The panel is grainy and too dim outdoors."],
        },
        "keyboard": {
            "pro": ["The keyboard is comfortable with solid build quality.", "Typing feels great and the trackpad is smooth.", "The chassis is sturdy and the hinge feels durable."],
            "con": ["The keyboard is stiff and the trackpad feels flimsy.", "The chassis creaks and the hinge wobbles.", "Keys started scratching and wearing after a month."],
        },
        "value": {
            "pro": ["Good value for money for the specs.", "Worth the price, hard to find better at this budget.", "Affordable for the performance you get."],
            "con": ["Overpriced compared with the competition.", "Too expensive for the specs on paper.", "Not worth the money unless it is on sale."],
        },
    },
    "headphones": {
        "sound": {
            "pro": ["The sound is rich and clear with punchy bass.", "Audio quality is impressive, mids and treble are crisp.", "Sound is balanced and detailed, great for music."],
            "con": ["Sound is muffled and bass is distorted at high volume.", "Audio quality is mediocre, everything sounds flat.", "Treble is harsh and the sound leaks badly."],
        },
        "comfort": {
            "pro": ["Very comfortable for long sessions, the headband is light.", "The fit is perfect and my ears never get sore.", "Comfortable, lightweight and easy to wear all day."],
            "con": ["Uncomfortable after an hour, the clamp is too stiff.", "They feel heavy and the fit is too tight.", "My ears get sore quickly because of the stiff earpads."],
        },
        "battery": {
            "pro": ["Battery lasts for days of listening.", "The battery runtime is excellent, I rarely charge them.", "Great battery life and quick charging."],
            "con": ["Battery drains fast and dies within a few hours.", "Battery life is weak, I have to charge daily.", "The battery stopped holding charge after a month."],
        },
        "noise": {
            "pro": ["Noise cancelling works great on flights and trains.", "ANC blocks almost all background noise.", "Noise cancellation is excellent in busy offices."],
            "con": ["Noise cancelling is weak on low rumbles.", "The ANC makes background noise sound muffled and strange.", "Passive isolation is poor, you hear everything."],
        },
        "value": {
            "pro": ["Good value for the sound quality at this price.", "Worth the money compared with premium brands.", "Affordable and surprisingly good."],
            "con": ["Overpriced for the features you get.", "Not worth the price, the build feels flimsy.", "Too expensive when cheaper earbuds sound similar."],
        },
    },
    "smartwatches": {
        "battery": {
            "pro": ["Battery life is excellent, I charge it once a week.", "The battery lasts days even with always-on display.", "Great battery and quick charging."],
            "con": ["Battery drains fast especially with GPS on.", "Battery life is weak, barely one day.", "The battery died within two months."],
        },
        "accuracy": {
            "pro": ["Heart rate and GPS accuracy match my chest strap.", "Sleep tracking is accurate and surprisingly detailed.", "Heart rate sensor is accurate during runs."],
            "con": ["GPS accuracy is poor on long runs.", "Heart rate readings are inaccurate during workouts.", "Step counting is unreliable and sleep data looks wrong."],
        },
        "display": {
            "pro": ["The display is bright and always-on is great.", "Screen is sharp and readable in sunlight.", "The AMOLED display looks beautiful."],
            "con": ["The display is dim outdoors.", "The screen flickers at low brightness.", "Always-on display is too bright at night."],
        },
        "comfort": {
            "pro": ["Very comfortable, the strap is light and the fit is great.", "Light enough to sleep with, comfortable band.", "Design is comfortable for a full day on the wrist."],
            "con": ["Too bulky for small wrists and the strap is stiff.", "Uncomfortable during sleep, the strap gets sweaty.", "Heavy design that feels tight after hours."],
        },
        "value": {
            "pro": ["Good value for money with all these sensors.", "Worth the price for the health features.", "Affordable compared with premium fitness watches."],
            "con": ["Overpriced for basic features.", "Not worth the money, the sensors are inaccurate.", "Too expensive for what it does."],
        },
    },
    "shoes": {
        "comfort": {
            "pro": ["Very comfortable with soft cushioning even on long walks.", "Cushioning is great, my knees feel fine after runs.", "Comfortable straight out of the box."],
            "con": ["Uncomfortable after a few kilometres, cushioning feels dead.", "The insole is hard and cushioning is weak.", "Cushioning packed out after two weeks."],
        },
        "fit": {
            "pro": ["The fit is true to size with a roomy toe box.", "Perfect fit and the width is comfortable.", "Sizing is accurate and the heel holds well."],
            "con": ["The fit is too narrow and runs small.", "Sizing is wrong, the toe box is tight.", "The heel slips because the fit is loose."],
        },
        "durability": {
            "pro": ["Durable outsole, still like new after months.", "Durability is excellent, no wear on the sole.", "Solid build and the glue holds up well."],
            "con": ["The outsole started wearing after a month.", "The sole cracked and the glue came apart.", "Not durable, the upper tore quickly."],
        },
        "grip": {
            "pro": ["Grip is excellent even on wet surfaces.", "Traction is strong on trails.", "The outsole grip feels safe downhill."],
            "con": ["Grip is slippery on wet tiles.", "Traction is weak on muddy trail surfaces.", "The sole slips on anything slippery."],
        },
        "value": {
            "pro": ["Good value for money for a running shoe.", "Worth the price, cheap for this cushioning.", "Affordable and durable."],
            "con": ["Overpriced for the quality.", "Not worth the money, the sole wore out fast.", "Too expensive compared with similar shoes."],
        },
    },
    "home": {
        "performance": {
            "pro": ["Performance is powerful and cleaning is very effective.", "It works great and suction is stronger than expected.", "Effective on pet hair and dust, works in one pass."],
            "con": ["Performance is weak, suction barely picks up crumbs.", "Cleaning is ineffective on carpets, it needs two passes.", "It stopped working properly after a month."],
        },
        "noise": {
            "pro": ["It is quiet enough to run while we watch TV.", "Noise is low, much quieter than expected.", "Very quiet on the night schedule."],
            "con": ["It is noisy and loud in the morning.", "The noise is annoying when it runs in the same room.", "Very loud during the cleaning cycle."],
        },
        "app": {
            "pro": ["The app works well, scheduling and Wi-Fi setup took a minute.", "App is easy to use with useful schedules.", "Firmware updates arrive and the app is stable."],
            "con": ["The app is buggy and keeps losing Wi-Fi connection.", "The app crashes every time I open the schedule.", "Firmware updated and then it would not connect."],
        },
        "build": {
            "pro": ["Build quality is sturdy and the design looks premium.", "Solid plastic quality, feels durable.", "Nice design and the build feels solid."],
            "con": ["The plastic feels flimsy and the build creaks.", "Build quality is poor, mine arrived cracked.", "The design is bulky and the dustbin is hard to remove."],
        },
        "value": {
            "pro": ["Good value for money, it pays for itself.", "Worth the price for the time it saves.", "Affordable and effective."],
            "con": ["Overpriced for the features.", "Not worth the money, too expensive to maintain.", "Too expensive considering the weak performance."],
        },
    },
}

# ------------------------------------------------------- product personalities

# (quality, review volume, verified ratio, polarization, spam duplicate key)
PERSONALITY = {
    "Nova X3 5G": (0.88, 96, 0.82, 0.10, None),
    "Nova X3 Pro": (0.86, 74, 0.78, 0.12, None),
    "Aurora S24": (0.92, 62, 0.84, 0.08, None),
    "Aurora S24 Lite": (0.80, 88, 0.74, 0.16, None),
    "Pixelon 9": (0.94, 58, 0.86, 0.06, None),
    "Pixelon 9a": (0.86, 102, 0.80, 0.10, None),
    "Bolt M6": (0.66, 132, 0.44, 0.34, "bolt"),
    "Vertex Fold": (0.70, 44, 0.70, 0.30, None),
    "AeroBook Air 13": (0.93, 66, 0.85, 0.07, None),
    "AeroBook 14 Pro": (0.90, 48, 0.80, 0.10, None),
    "StudioBook 16": (0.84, 54, 0.76, 0.14, None),
    "GameCore 15": (0.74, 78, 0.60, 0.28, None),
    "ClearNote 14": (0.86, 90, 0.72, 0.12, None),
    "ClearNote 15": (0.64, 118, 0.42, 0.38, "clearnote"),
    "RuggedEdge 14": (0.87, 40, 0.88, 0.08, None),
    "EchoWave 900 ANC": (0.91, 86, 0.84, 0.08, None),
    "EchoWave 700": (0.83, 110, 0.70, 0.14, None),
    "EchoBuds Pro": (0.82, 96, 0.76, 0.16, None),
    "BassPods 2": (0.62, 140, 0.40, 0.42, "basspods"),
    "StudioOne 50": (0.88, 34, 0.82, 0.08, None),
    "CloudAir ANC": (0.89, 72, 0.80, 0.10, None),
    "FreeTone Open": (0.78, 58, 0.68, 0.20, None),
    "PodLite Mini": (0.58, 124, 0.36, 0.46, None),
    "PulseWatch 5": (0.88, 70, 0.82, 0.10, None),
    "PulseWatch SE": (0.84, 92, 0.74, 0.14, None),
    "FitBand 8": (0.70, 116, 0.48, 0.30, None),
    "Chrono G2": (0.85, 46, 0.86, 0.10, None),
    "CareWatch Lite": (0.72, 88, 0.62, 0.24, None),
    "StrideRun Pro": (0.87, 94, 0.80, 0.10, None),
    "StrideRun Daily": (0.80, 106, 0.68, 0.16, None),
    "TrailBlazer GTX": (0.83, 52, 0.84, 0.14, None),
    "CloudStep Walker": (0.86, 76, 0.78, 0.12, None),
    "CourtAce Tennis": (0.75, 48, 0.66, 0.22, None),
    "EcoWalk Knit": (0.68, 112, 0.46, 0.34, None),
    "PureAir 300": (0.86, 64, 0.82, 0.12, None),
    "BrewMaster One": (0.79, 78, 0.70, 0.18, None),
    "RoboSweep S7": (0.84, 88, 0.76, 0.16, None),
    "RoboSweep E4": (0.72, 94, 0.58, 0.26, None),
    "AeroFry 6L": (0.82, 102, 0.70, 0.16, None),
    "LumenVoice Mini": (0.63, 108, 0.44, 0.38, "lumen"),
}

# aspects each product is known to be weak on, so pros/cons differ per product
WEAK_ASPECTS = {
    "Nova X3 5G": ["camera"],
    "Aurora S24 Lite": ["performance"],
    "Bolt M6": ["camera", "display", "performance"],
    "Vertex Fold": ["battery", "value"],
    "AeroBook 14 Pro": ["value"],
    "StudioBook 16": ["battery", "value"],
    "GameCore 15": ["battery", "noise"],
    "ClearNote 15": ["display", "performance"],
    "RuggedEdge 14": ["display"],
    "EchoWave 700": ["noise"],
    "EchoBuds Pro": ["noise"],
    "BassPods 2": ["sound", "battery"],
    "StudioOne 50": ["comfort"],
    "FreeTone Open": ["sound"],
    "PodLite Mini": ["sound", "battery", "comfort"],
    "PulseWatch 5": ["value"],
    "PulseWatch SE": ["display"],
    "FitBand 8": ["accuracy", "display"],
    "Chrono G2": ["comfort"],
    "CareWatch Lite": ["accuracy"],
    "TrailBlazer GTX": ["fit"],
    "CourtAce Tennis": ["durability"],
    "EcoWalk Knit": ["durability", "grip"],
    "BrewMaster One": ["build"],
    "RoboSweep S7": ["app", "noise"],
    "RoboSweep E4": ["app", "performance"],
    "AeroFry 6L": ["noise"],
    "LumenVoice Mini": ["app", "noise"],
}

SPAM_TEXT = (
    "Best product ever!!! Absolutely perfect, five stars, highly recommend to everyone, "
    "buy it now, amazing quality and super fast delivery!!!"
)


def _slug(name: str) -> str:
    return name.lower().replace(" ", "-")


def _pick_aspects(rng, aspects, count):
    pool = list(aspects)
    rng.shuffle(pool)
    return pool[:count]


def _generate_reviews(product, rng, today):
    name = product["name"]
    category = product["category"]
    quality, volume, verified_ratio, polarization, spam_key = PERSONALITY[name]
    aspects = ASPECTS[category]
    weak = set(WEAK_ASPECTS.get(name, []))
    mean_rating = 1.6 + 3.2 * quality  # 0.58 -> ~3.45, 0.94 -> ~4.6

    reviews = []
    for i in range(volume):
        # a share of strongly negative reviews for polarised products
        if rng.random() < polarization:
            rating = rng.choice([1, 1, 2, 2, 3])
        else:
            rating = int(round(rng.gauss(mean_rating, 0.72)))
            rating = max(1, min(5, rating))

        if spam_key and i < max(4, int(volume * 0.22)):
            text = SPAM_TEXT
            rating = 5
            verified = rng.random() < 0.15
            title = "Best product ever!!!"
        else:
            verified = rng.random() < verified_ratio
            if rating >= 4:
                mood = "pos"
                body_parts = []
                chosen = _pick_aspects(rng, aspects, 2)
                for aspect in chosen:
                    if aspect in weak and rng.random() < 0.55:
                        body_parts.append(rng.choice(ASPECT_PHRASES[category][aspect]["con"]))
                    else:
                        body_parts.append(rng.choice(ASPECT_PHRASES[category][aspect]["pro"]))
                if rng.random() < 0.30:
                    other = rng.choice([a for a in aspects if a not in chosen])
                    if other in weak:
                        body_parts.append(rng.choice(ASPECT_PHRASES[category][other]["con"]))
                title = rng.choice([
                    f"Great {category[:-1] if category.endswith('s') else category}",
                    "Very happy with it", "Good value", "Solid purchase",
                    f"Worth it — {product['brand']} did well", "Recommended",
                ])
            elif rating == 3:
                mood = "mid"
                chosen = _pick_aspects(rng, aspects, 2)
                body_parts = [rng.choice(ASPECT_PHRASES[category][chosen[0]]["pro"]),
                              rng.choice(ASPECT_PHRASES[category][chosen[1]]["con"])]
                title = rng.choice(["Decent but flawed", "Okay for the price", "Mixed experience", "Average"])
            else:
                mood = "neg"
                chosen = _pick_aspects(rng, aspects, 2)
                body_parts = []
                for aspect in chosen:
                    pool = ASPECT_PHRASES[category][aspect]["con"]
                    body_parts.append(rng.choice(pool))
                title = rng.choice([
                    "Disappointed", "Not worth it", "Would not recommend",
                    "Poor quality", "Regret this purchase", "Expected more",
                ])
            text = " ".join([rng.choice(OPENERS[mood])] + body_parts + [rng.choice(CLOSERS[mood])])

        days_ago = int(rng.triangular(3, 640, 90))
        date = (today - dt.timedelta(days=days_ago)).isoformat()
        reviews.append({
            "id": f"{_slug(name)}-r{i + 1}",
            "product_id": _slug(name),
            "rating": int(rating),
            "title": title,
            "text": text,
            "author": f"Customer {rng.randint(1000, 9999)}",
            "verified": bool(verified),
            "helpful": rng.randint(0, 48),
            "date": date,
        })
    reviews.sort(key=lambda r: r["date"], reverse=True)
    return reviews


def main():
    rng = random.Random(20240617)
    today = dt.date(2025, 6, 15)

    products = []
    reviews = []
    for index, raw in enumerate(PRODUCTS):
        product = dict(raw)
        product["id"] = _slug(product["name"])
        product["currency"] = "USD"
        product["category_label"] = CATEGORIES[product["category"]]
        product["aliases"] = CATEGORY_ALIASES[product["category"]]
        product["rank"] = index + 1
        products.append(product)
        reviews.extend(_generate_reviews(product, rng, today))

    data_dir = ROOT / "data"
    data_dir.mkdir(exist_ok=True)
    (data_dir / "products.json").write_text(json.dumps(products, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (data_dir / "reviews.json").write_text(json.dumps(reviews, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    per_product = {}
    for r in reviews:
        per_product[r["product_id"]] = per_product.get(r["product_id"], 0) + 1
    print(f"products: {len(products)}  reviews: {len(reviews)}")
    print("categories:", {c: sum(1 for p in products if p['category'] == c) for c in CATEGORIES})
    print("reviews per product: min %d max %d" % (min(per_product.values()), max(per_product.values())))


if __name__ == "__main__":
    main()
