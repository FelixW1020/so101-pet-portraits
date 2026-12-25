"""What makes each animal look like itself, told to the picture maker only. Without it, FLUX drew zebras without stripes,
a walrus as a capybara and an axolotl as a mouse (25 Dec). The words the artist is trained on stay as a person would say them."""

HINTS = {
    "ferret": "long thin body, short legs, small round ears", "chinchilla": "big round ears, bushy tail, round body", "hamster": "round body, tiny ears, tiny tail",
    "guinea pig": "oblong round body, no tail, small floppy ears", "mouse": "big round ears, long thin tail, pointed nose", "hedgehog": "spiky back, small pointed snout",
    "gecko": "long tail, four feet with round toe pads, big eyes", "bearded dragon": "a lizard with a spiky beard under its chin and a triangular head",
    "parrot": "big curved hooked beak, long tail feathers", "cockatoo": "a tall crest of feathers on its head, curved hooked beak", "budgie": "tiny curved beak, long tail, a few stripes on the wing",
    "parakeet": "tiny curved beak, long tail", "goldfish": "large flowing tail fin, round body", "tortoise": "high domed shell with a few large plates, thick legs",
    "horse": "long face, mane, long tail, hooves", "donkey": "very long upright ears, short mane, thin tail with a tuft", "cow": "short horns, ears to the side, big muzzle, udder, a few large patches",
    "Highland cow": "long shaggy fringe over its eyes, long wide horns", "bull": "big horns, strong shoulders", "calf": "small cow with a few large patches",
    "pig": "round flat snout with two nostrils, curly tail, floppy ears", "sheep": "woolly cloud-shaped body, plain face, thin legs", "ram": "big curled horns, woolly body",
    "goat": "two curved horns, a beard under the chin, short tail", "chicken": "a comb on its head, a wattle, a pointed beak", "chick": "small round fluffy bird with a tiny beak",
    "rooster": "large comb and wattle, big curved tail feathers", "duck": "flat broad bill, webbed feet", "goose": "long neck, flat bill, webbed feet",
    "turkey": "a big round fan of tail feathers, a wattle hanging from its beak", "llama": "long neck, banana-shaped upright ears, woolly body", "alpaca": "long neck, fluffy round hair on its head, woolly body",
    "lion": "a big mane around its face, a tuft at the end of its tail", "lioness": "no mane, round ears, a tuft at the end of its tail", "lion cub": "round ears, a tuft at the end of its tail",
    "tiger": "bold black stripes on its body, legs and tail", "leopard": "large spots all over its body, long tail", "cheetah": "a black tear line from each eye to the mouth, some round spots, slim body",
    "elephant": "long trunk, big ears", "African elephant": "long trunk, very large ears, two tusks", "giraffe": "very long neck, two small horns, a few large patches",
    "zebra": "bold black stripes over its whole body, an upright mane", "rhinoceros": "a large horn and a small horn on its nose", "hippopotamus": "huge wide mouth and snout, tiny ears, barrel body",
    "kangaroo": "strong long hind legs, small arms, thick long tail, a pouch", "koala": "big round fluffy ears, large oval nose", "panda": "black patches around its eyes, black ears, black legs",
    "red panda": "ringed bushy tail, white face patches, pointed ears", "bear": "round ears, big snout, short tail", "polar bear": "long neck, small round ears, large paws",
    "wolf": "pointed ears, long snout, bushy tail", "fox": "large pointed ears, narrow snout, big bushy tail", "deer": "slender legs, short tail, large ears", "stag": "large branching antlers",
    "moose": "huge flat shovel-shaped antlers, long droopy nose", "bison": "huge shaggy hump and head, short curved horns, a beard", "camel": "a big hump on its back, long curved neck",
    "two-humped camel": "two big humps on its back, long curved neck", "hyena": "sloping back, spots, large round ears, short mane", "capybara": "large blunt square snout, tiny ears, barrel body, no tail",
    "anteater": "a very long thin tubular snout, a huge bushy tail", "armadillo": "a shell of bands across its back, pointed snout, long ears", "raccoon": "a black mask around its eyes, a ringed tail",
    "skunk": "a broad white stripe down its back, a huge bushy tail held up", "badger": "a striped face with bands from nose to ears, short legs", "otter": "long sleek body, thick tail, webbed feet, whiskers, small ears",
    "sea otter": "floating on its back, paws on its chest, whiskers", "beaver": "a broad flat paddle tail with a grid pattern, two big front teeth", "squirrel": "a large curled bushy tail",
    "chipmunk": "stripes along its back, chubby cheeks, thin bushy tail", "porcupine": "long sharp quills all over its back and tail", "meerkat": "standing upright, slim, dark patches around its eyes",
    "platypus": "a wide flat duck bill, webbed feet, a flat paddle tail", "monkey": "a long curled tail, round ears, a flat face", "baboon": "a long dog-like snout, a mane, a curved tail",
    "gorilla": "huge shoulders and arms, a heavy brow, small ears", "chimpanzee": "large round ears, long arms, bare face", "orangutan": "very long arms, shaggy long hair, wide cheek pads",
    "lemur": "a very long striped ringed tail, big round eyes, a pointed snout", "sloth": "long arms with long curved claws, dark eye stripes, a smiling face", "bat": "two wide webbed wings, big ears, small body",
    "dolphin": "a beak-like snout, a curved back fin, a tail fluke", "whale": "huge body, a tail fluke, long flippers", "sperm whale": "a huge square blunt head, a tail fluke", "orca": "a tall back fin, a white patch behind the eye, a white belly line, black body shown by lines",
    "narwhal": "one very long straight spiral tusk from its head, a tail fluke", "shark": "a triangular back fin, gill slits, sharp teeth", "hammerhead shark": "a wide flat hammer-shaped head with an eye at each end, a back fin",
    "stingray": "a flat diamond-shaped body, a long whip tail", "clownfish": "three broad white bands around its body, rounded fins", "seahorse": "a long tube snout, a curled tail, a small crown, ridges on its belly",
    "seal": "front flippers, whiskers, no legs, a tail flipper", "walrus": "two long tusks, thick whiskers, flippers, no legs", "octopus": "a round head, eight curling arms with a few suckers", "squid": "a long pointed body with two triangle fins, ten arms at the bottom",
    "jellyfish": "a round bell, long wavy tentacles", "crab": "a wide shell, two large claws, eight legs", "hermit crab": "a crab with two claws coming out of a spiral snail shell", "lobster": "two huge claws, long antennae, a segmented tail with a fan",
    "starfish": "five thick arms", "owl": "a round face, two very large eyes, a small beak", "eagle": "a strong hooked beak, large wings, talons", "penguin": "an upright body, a white belly shape, flippers, a short beak",
    "flamingo": "one very long curved neck, a bent beak, very long thin legs", "peacock": "a fan of tail feathers with a few eye spots, a small crest", "swan": "a long S-shaped neck, a flat bill with a knob",
    "pigeon": "a small head, a plump chest, a short beak", "crow": "a strong straight beak, sleek body", "toucan": "an enormous thick curved beak", "hummingbird": "a very long thin needle beak, tiny body, fast narrow wings",
    "pelican": "a very long beak with a big throat pouch", "ostrich": "a long bare neck, long strong legs, a fluffy round body", "seagull": "a hooked beak, long wings, webbed feet",
    "woodpecker": "a long pointed chisel beak, a pointed crest, clinging to a tree trunk", "robin": "a small round bird, a short thin beak, a chest patch line", "crocodile": "a long jaw with teeth, a ridged back, a thick tail",
    "lizard": "a long tail, four splayed legs with toes", "chameleon": "a spiral curled tail, a cone-shaped eye, a crest on its head, gripping toes", "iguana": "spines along its back, a hanging throat flap, a long striped tail",
    "snake": "one long smooth body without legs", "cobra": "a wide flat hood behind its head", "turtle": "a round shell with a few large plates, a small head", "sea turtle": "long front flippers, a shell with a few large plates",
    "frog": "big bulging eyes on top of its head, a wide mouth, long folded hind legs", "salamander": "a smooth long body, a long tail, four short legs, a rounded head", "axolotl": "three feathery gills on each side of its wide head, a wide smile, a long tail with a fin, four short legs",
    "butterfly": "two pairs of large wings, a thin body, two antennae", "moth": "two pairs of wide wings, a fat body, two feathery antennae", "bee": "a striped oval body, two pairs of wings, a stinger, two antennae",
    "dragonfly": "a long thin body, four long narrow wings, big eyes", "ladybug": "a round domed back with a middle line and a few big spots, a small head", "ant": "a body of three round parts, six thin legs, two bent antennae",
    "grasshopper": "very long folded hind legs, long antennae, a long body", "spider": "a round body in two parts, eight long legs", "scorpion": "two claws, eight legs, a curled tail with a stinger",
    "snail": "a spiral shell, two eye stalks", "caterpillar": "a long body of many round segments, many little feet", "praying mantis": "a triangular head, two folded spiked front legs, a long thin body",
}


def hint(animal, text):
    """The hint of the longest name found in the text, so an axolotl is not told to look like a salamander."""
    low = f" {text.lower()} "
    for k in sorted(HINTS, key=len, reverse=True):
        if f" {k.lower()} " in low:
            return HINTS[k]
    return HINTS.get(animal, "")
