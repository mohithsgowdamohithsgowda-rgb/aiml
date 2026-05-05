"""
create_dataset.py
-----------------
This script sets up the label taxonomy used for classification.
It maps ImageNet-1k class indices to our custom super-categories so we can
display meaningful labels (Animal, Vehicle, Person, Tree/Plant, Object, etc.)

Run once to generate: dataset/label_map.json
"""

import json, os

# ── Super-category groups ────────────────────────────────────────────────────
# Keys = display name   Values = list of ImageNet synset words (lowercase, partial match)

SUPER_CATEGORIES = {
    "Human / Person": [
        "person", "man", "woman", "child", "boy", "girl", "baby",
        "baseball player", "basketball player", "soccer player",
        "ballplayer", "scuba diver", "parachutist", "groom", "bridegroom"
    ],
    "Animal – Mammal": [
        "dog", "cat", "horse", "cow", "elephant", "bear", "lion", "tiger",
        "wolf", "fox", "deer", "rabbit", "hamster", "squirrel", "monkey",
        "gorilla", "chimpanzee", "panda", "zebra", "giraffe", "hippo",
        "rhinoceros", "seal", "otter", "dolphin", "whale", "bat", "mole",
        "pig", "sheep", "goat", "donkey", "llama", "camel"
    ],
    "Animal – Bird": [
        "bird", "hen", "chicken", "rooster", "duck", "goose", "turkey",
        "peacock", "parrot", "macaw", "cockatoo", "eagle", "hawk", "falcon",
        "owl", "penguin", "flamingo", "crane", "heron", "pelican", "toucan",
        "hummingbird", "sparrow", "robin", "finch", "swallow", "jay",
        "magpie", "crow", "raven", "pigeon", "dove"
    ],
    "Animal – Reptile / Amphibian": [
        "snake", "lizard", "gecko", "iguana", "chameleon", "turtle",
        "tortoise", "crocodile", "alligator", "frog", "toad", "salamander",
        "newt", "dinosaur"
    ],
    "Animal – Aquatic": [
        "fish", "shark", "ray", "goldfish", "salmon", "trout", "tuna",
        "clownfish", "jellyfish", "starfish", "crab", "lobster", "shrimp",
        "octopus", "squid", "sea horse", "seahorse", "eel"
    ],
    "Animal – Insect / Arachnid": [
        "insect", "butterfly", "moth", "bee", "wasp", "ant", "beetle",
        "dragonfly", "grasshopper", "cricket", "cockroach", "fly",
        "mosquito", "spider", "scorpion", "tick", "caterpillar", "ladybug",
        "firefly", "praying mantis"
    ],
    "Tree / Plant": [
        "tree", "oak", "pine", "palm", "maple", "willow", "birch", "spruce",
        "fir", "cedar", "bamboo", "cactus", "fern", "moss", "flower",
        "rose", "tulip", "sunflower", "daisy", "orchid", "lily", "lotus",
        "grass", "bush", "shrub", "vine", "mushroom", "fungus", "algae",
        "seaweed", "corn", "wheat", "rice plant", "bonsai"
    ],
    "Vehicle – Land": [
        "car", "automobile", "truck", "bus", "van", "jeep", "taxi",
        "ambulance", "fire engine", "police car", "motorcycle", "bike",
        "bicycle", "scooter", "tractor", "bulldozer", "forklift",
        "train", "locomotive", "subway", "tram", "trolleybus", "rickshaw",
        "tank", "limousine", "convertible", "minivan", "pickup"
    ],
    "Vehicle – Air": [
        "airplane", "aircraft", "jet", "helicopter", "biplane", "airship",
        "balloon", "glider", "drone", "fighter jet", "bomber", "space shuttle",
        "rocket"
    ],
    "Vehicle – Water": [
        "boat", "ship", "sailboat", "yacht", "canoe", "kayak", "ferry",
        "submarine", "aircraft carrier", "speedboat", "rowboat", "lifeboat",
        "catamaran", "tugboat", "warship", "cruise ship"
    ],
    "Food": [
        "food", "fruit", "vegetable", "pizza", "burger", "sandwich",
        "bread", "cake", "cookie", "donut", "ice cream", "sushi", "noodle",
        "soup", "salad", "steak", "chicken", "fish and chips", "hot dog",
        "taco", "burrito", "apple", "banana", "orange", "strawberry",
        "grape", "watermelon", "pineapple", "mango", "cherry", "pear",
        "peach", "lemon", "lime", "carrot", "broccoli", "potato", "tomato",
        "cucumber", "onion", "mushroom food", "cheese", "egg", "milk",
        "coffee", "tea", "juice", "wine", "beer"
    ],
    "Furniture / Indoor": [
        "chair", "table", "desk", "sofa", "couch", "bed", "cabinet",
        "bookcase", "shelf", "wardrobe", "dresser", "lamp", "mirror",
        "clock", "television", "computer", "laptop", "keyboard", "mouse",
        "phone", "refrigerator", "microwave", "oven", "washing machine",
        "bathtub", "toilet", "sink", "shower"
    ],
    "Building / Structure": [
        "building", "house", "church", "castle", "tower", "bridge",
        "barn", "lighthouse", "stadium", "skyscraper", "palace",
        "temple", "mosque", "cathedral", "prison", "hospital", "school",
        "mall", "restaurant", "hotel", "apartment", "cottage", "hut",
        "garage", "warehouse", "factory", "dam", "tunnel", "arch"
    ],
    "Clothing / Fashion": [
        "shirt", "dress", "coat", "jacket", "pants", "trousers", "skirt",
        "hat", "cap", "helmet", "shoe", "boot", "sneaker", "sandal",
        "glove", "scarf", "tie", "suit", "uniform", "swimsuit", "sock",
        "underwear", "bra", "bikini", "vest", "hoodie", "sweater"
    ],
    "Sports / Recreation": [
        "ball", "football", "basketball", "baseball", "tennis", "golf",
        "volleyball", "soccer ball", "rugby ball", "cricket ball",
        "bowling", "skateboard", "surfboard", "snowboard", "ski",
        "fishing rod", "bicycle sport", "canoe sport", "archery",
        "boxing glove", "dumbbell", "barbell", "treadmill", "trampoline",
        "frisbee", "yo-yo", "kite"
    ],
    "Electronics / Technology": [
        "camera", "telescope", "microscope", "radio", "speaker",
        "headphone", "microphone", "projector", "printer", "scanner",
        "hard drive", "usb", "battery", "solar panel", "windmill",
        "satellite", "antenna", "circuit board", "robot"
    ],
    "Weapon / Tool": [
        "gun", "rifle", "pistol", "sword", "knife", "axe", "spear",
        "bow", "crossbow", "cannon", "grenade", "bomb", "hammer", "wrench",
        "screwdriver", "drill", "saw", "chainsaw", "shovel", "rake",
        "scissors", "needle", "syringe"
    ],
    "Nature / Landscape": [
        "mountain", "volcano", "glacier", "waterfall", "river", "lake",
        "ocean", "sea", "beach", "desert", "forest", "jungle", "swamp",
        "cave", "canyon", "cliff", "island", "reef", "cloud", "sky",
        "rainbow", "aurora", "lightning", "fog", "snow", "ice", "fire",
        "lava", "rock", "stone", "sand", "soil"
    ],
    "Object – Misc": []  # catch-all
}


def build_label_map():
    """Return a dict: imagenet_label_str -> super_category"""
    label_map = {}
    for cat, keywords in SUPER_CATEGORIES.items():
        for kw in keywords:
            label_map[kw.lower()] = cat
    return label_map


def save_label_map(path="dataset/label_map.json"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lm = build_label_map()
    # Also save the ordered category list for the UI
    data = {
        "label_map": lm,
        "categories": list(SUPER_CATEGORIES.keys())
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"✅ Label map saved → {path}  ({len(lm)} keyword mappings, {len(SUPER_CATEGORIES)} super-categories)")


if __name__ == "__main__":
    save_label_map()
