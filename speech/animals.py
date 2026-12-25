"""The 120 animals, and descriptions of them the way a person would ask for a drawing.

    python animals.py            # counts and a few examples
"""
from __future__ import annotations

import hashlib
import random

# name: (what people also call it or breeds of it, kind). Kinds share poses and features.
ANIMALS = {
    # pets
    "dog": ("corgi, beagle, poodle, dachshund, golden retriever, German shepherd, bulldog, chihuahua, husky, greyhound, terrier, dalmatian, pug, border collie, Great Dane", "legs"),
    "cat": ("tabby cat, Siamese cat, Persian cat, Maine Coon cat, sphynx cat, kitten, short-haired cat, long-haired cat", "legs"),
    "rabbit": ("lop-eared rabbit, bunny, wild rabbit, dwarf rabbit", "legs"),
    "hamster": ("Syrian hamster, dwarf hamster", "small"), "guinea pig": ("long-haired guinea pig", "small"),
    "ferret": ("", "small"), "chinchilla": ("", "small"), "mouse": ("field mouse", "small"),
    "hedgehog": ("", "small"), "gecko": ("leopard gecko", "crawl"), "bearded dragon": ("", "crawl"),
    "parrot": ("macaw, cockatoo, African grey parrot", "bird"), "budgie": ("parakeet", "bird"),
    "goldfish": ("fancy goldfish", "fish"), "tortoise": ("giant tortoise", "crawl"),
    # farm
    "horse": ("pony, Arabian horse, draft horse, foal", "legs"), "donkey": ("", "legs"), "cow": ("calf, Highland cow, bull", "legs"),
    "pig": ("piglet, pot-bellied pig", "legs"), "sheep": ("lamb, ram", "legs"), "goat": ("billy goat, baby goat", "legs"),
    "chicken": ("hen, chick", "bird"), "rooster": ("", "bird"), "duck": ("mallard, duckling", "bird"), "goose": ("", "bird"),
    "turkey": ("", "bird"), "llama": ("", "legs"), "alpaca": ("", "legs"),
    # wild, on legs
    "lion": ("lioness, lion with a big mane, lion cub", "legs"), "tiger": ("tiger cub", "legs"), "leopard": ("", "legs"),
    "cheetah": ("", "legs"), "elephant": ("African elephant, baby elephant", "legs"), "giraffe": ("baby giraffe", "legs"),
    "zebra": ("", "legs"), "rhinoceros": ("rhino", "legs"), "hippopotamus": ("hippo", "legs"), "kangaroo": ("kangaroo with a joey", "legs"),
    "koala": ("", "climb"), "panda": ("giant panda, panda cub", "legs"), "red panda": ("", "legs"),
    "bear": ("grizzly bear, black bear, bear cub", "legs"), "polar bear": ("", "legs"), "wolf": ("", "legs"),
    "fox": ("red fox, fennec fox, arctic fox", "legs"), "deer": ("stag, doe, fawn", "legs"), "moose": ("", "legs"),
    "bison": ("", "legs"), "camel": ("two-humped camel, dromedary", "legs"),
    "hyena": ("", "legs"), "capybara": ("", "legs"), "anteater": ("", "legs"),
    "armadillo": ("", "small"), "raccoon": ("", "legs"), "skunk": ("", "legs"), "badger": ("", "legs"), "otter": ("sea otter", "small"),
    "beaver": ("", "small"), "squirrel": ("red squirrel", "small"), "chipmunk": ("", "small"), "porcupine": ("", "small"),
    "meerkat": ("", "small"), "platypus": ("", "small"),
    "monkey": ("spider monkey, baboon", "climb"), "gorilla": ("", "climb"), "chimpanzee": ("chimp", "climb"),
    "orangutan": ("", "climb"), "lemur": ("ring-tailed lemur", "climb"), "sloth": ("", "climb"), "bat": ("fruit bat", "wings"),
    # sea
    "dolphin": ("bottlenose dolphin", "fish"), "whale": ("blue whale, humpback whale, sperm whale", "fish"), "orca": ("killer whale", "fish"),
    "narwhal": ("", "fish"), "shark": ("great white shark, hammerhead shark", "fish"), "stingray": ("manta ray", "fish"),
    "clownfish": ("", "fish"), "seahorse": ("", "fish"), "seal": ("sea lion, baby seal", "shore"),
    "walrus": ("", "shore"), "octopus": ("", "sea"), "squid": ("", "sea"), "jellyfish": ("", "sea"), "crab": ("hermit crab", "shore"),
    "lobster": ("", "shore"), "starfish": ("", "still"),
    # birds
    "owl": ("barn owl, snowy owl", "bird"), "eagle": ("bald eagle, hawk", "bird"), "penguin": ("emperor penguin, baby penguin", "stand"),
    "flamingo": ("", "stand"), "peacock": ("peacock with its tail open", "stand"), "swan": ("", "bird"), "pigeon": ("dove", "bird"),
    "crow": ("raven", "bird"), "toucan": ("", "bird"), "hummingbird": ("", "bird"), "pelican": ("", "bird"), "ostrich": ("emu", "stand"),
    "seagull": ("", "bird"), "woodpecker": ("", "bird"), "robin": ("sparrow", "bird"),
    # reptiles, amphibians
    "crocodile": ("alligator", "crawl"), "lizard": ("", "crawl"), "chameleon": ("", "crawl"), "iguana": ("", "crawl"),
    "snake": ("cobra, python snake, rattlesnake", "snake"), "turtle": ("sea turtle", "crawl"), "frog": ("tree frog, toad", "frog"),
    "salamander": ("axolotl", "crawl"),
    # small things
    "butterfly": ("monarch butterfly, moth", "wings"), "bee": ("bumblebee, wasp", "wings"), "dragonfly": ("", "wings"),
    "ladybug": ("", "bug"), "ant": ("", "bug"), "grasshopper": ("cricket insect", "bug"),
    "spider": ("tarantula", "bug"), "scorpion": ("", "bug"), "snail": ("", "still"), "caterpillar": ("", "still"), "praying mantis": ("", "bug"),
}
# Never trained on: each has a close relative that is.
UNSEEN = ["guinea pig", "goose", "alpaca", "leopard", "bison", "hyena", "chipmunk", "orangutan", "narwhal", "toucan", "iguana", "ladybug"]

_any = ["", "", "seen from the side", "seen from the front"]
POSES = {
    "legs": ["standing", "sitting", "lying down", "walking", "running", "jumping", "sleeping", "looking back", "standing on its hind legs"] + _any,
    "small": ["sitting", "standing up", "walking", "curled up asleep", "eating", "running"] + _any,
    "climb": ["sitting", "hanging from a branch", "climbing", "walking", "sleeping"] + _any,
    "bird": ["standing", "flying", "perched on a branch", "with its wings spread", "walking", "sleeping"] + _any,
    "stand": ["standing", "walking", "running", "looking down", "standing on one leg"] + _any,
    "fish": ["swimming", "swimming to the left", "swimming to the right", "leaping out of the water", "diving"] + _any[:3],
    "sea": ["swimming", "floating", "resting"] + _any[:3],
    "shore": ["resting on a rock", "on the beach", "looking up", "crawling"] + _any,
    "crawl": ["walking", "resting", "looking up", "climbing", "seen from above"] + _any,
    "snake": ["coiled up", "slithering", "raising its head", "hanging from a branch"] + _any[:2],
    "frog": ["sitting", "jumping", "swimming", "with its mouth open"] + _any,
    "wings": ["flying", "resting with its wings open", "seen from above", "on a flower"] + _any[:3],
    "bug": ["walking", "seen from above", "on a leaf", "resting"] + _any[:3],
    "still": ["", "", "crawling", "on a leaf", "seen from the side", "seen from above"],
}
FEATURES = {
    "legs": ["with big ears", "with a long tail", "with a fluffy tail", "with its tongue out", "with a collar", "with short legs", "with its tail up"],
    "small": ["with big eyes", "with whiskers", "with round ears", "holding food"], "climb": ["with long arms", "with big eyes", "with a round belly"],
    "bird": ["with a long beak", "with big eyes", "with a crest on its head", "with long tail feathers"], "stand": ["with long legs", "with its head up"],
    "fish": ["with a big tail", "with its mouth open", "with bubbles"], "sea": ["with long arms", "with bubbles"], "shore": ["with big claws or flippers", "with big eyes"],
    "crawl": ["with a long tail", "with its mouth open", "with big eyes"], "snake": ["with its tongue out", "with stripes"], "frog": ["with big eyes"],
    "wings": ["with spotted wings", "with big wings"], "bug": ["with long antennae", "with long legs"], "still": ["with big eyes"],
}
LOOKS = ["", "", "", "", "cute", "chubby", "baby", "small", "big", "happy", "sleepy", "old", "fluffy", "skinny"]
SAY = ["{}", "{}", "draw {}", "draw me {}", "can you draw {}", "I want {}", "please draw {}", "{} please", "a drawing of {}"]


def article(s):
    return ("an " if s[0].lower() in "aeiou" else "a ") + s


def describe(name, rng):
    """One description, e.g. "a chubby corgi sitting with big ears"."""
    also, kind = ANIMALS[name]
    also = [a.strip() for a in also.split(",") if a.strip()]
    noun = rng.choice(also) if also and rng.random() < 0.65 else name
    look = rng.choice(LOOKS)
    if look and (look in noun or (look == "fluffy" and kind not in ("legs", "small", "climb", "bird")) or (look == "baby" and noun != name)):
        look = ""
    pose = rng.choice(POSES[kind])
    feature = rng.choice(FEATURES[kind]) if rng.random() < 0.35 and " with " not in noun and "with" not in pose else ""
    front = pose if pose in ("sitting", "standing", "running", "sleeping", "walking", "flying", "swimming", "jumping") and rng.random() < 0.4 else ""
    words = [look, front, noun, "" if front else pose, feature]
    return article(" ".join(w for w in words if w))


def descriptions(name, n, seed=0):
    """n descriptions of one animal, as few repeats as its list of poses allows."""
    rng, seen, out = random.Random(f"{seed}-{name}"), {}, []
    while len(out) < n:
        for _ in range(20):
            d = describe(name, rng)
            if d not in seen:
                break
        seen[d] = 1
        out.append(d)
    return out


def held_back(description):
    """The same 10% of descriptions on every machine; they are never trained on."""
    return int(hashlib.md5(description.encode()).hexdigest(), 16) % 10 == 0


def say(description, rng):
    """The description inside a spoken request, for training."""
    return rng.choice(SAY).format(description)


def names():
    """Every word for an animal -> its name in ANIMALS, longest first (so "polar bear" wins over "bear")."""
    w = {n: n for n in ANIMALS}
    for n, (also, _) in ANIMALS.items():
        for a in also.split(","):
            a = a.strip().split(" with ")[0].lower()
            if a:
                w.setdefault(a, n)
    return dict(sorted(w.items(), key=lambda kv: -len(kv[0])))


assert len(ANIMALS) == 120, len(ANIMALS)
assert len(UNSEEN) == 12 and all(u in ANIMALS for u in UNSEEN)

if __name__ == "__main__":
    all_ = {n: descriptions(n, 300) for n in ANIMALS}
    flat = [d for n in all_ for d in all_[n]]
    print(len(ANIMALS), "animals,", len(flat), "descriptions,", len(set(flat)), "different,", sum(map(held_back, flat)), "held back")
    print("fewest different:", sorted((len(set(v)), k) for k, v in all_.items())[:6])
    r = random.Random(1)
    for n in ("dog", "hamster", "owl", "octopus", "snail", "snake"):
        print(f"  {n}: ", "; ".join(r.sample(all_[n], 4)))
