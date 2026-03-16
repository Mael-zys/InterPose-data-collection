action_class_list = [
    # Basic interaction actions
    "pick up", "put down", "grasp", "release", "hold", "carry", "lift", "drop", 
    "throw", "catch", "toss", "pass", "push", "pull", "drag", "slide", "move",
    
    # Object arrangement and placement
    "arrange", "stack", "unstack", "insert", "remove", "place", "position", 
    "hand to", "take from", "give", "receive",
    
    # Object manipulation
    "flip", "turn", "rotate", "spin", "twist", "fold", "unfold", "bend", 
    "straighten", "stretch", "compress", "squeeze", "press",
    
    # Contact actions
    "tap", "touch", "poke", "rub", "wipe", "scratch", "stroke", "pat", 
    "hit", "knock", "punch", "slap", "kick", "step on", "point at",
    
    # Opening/closing actions
    "open", "close", "lock", "unlock", "tie", "untie", "fasten", "unfasten", 
    "button", "unbutton", "zip", "unzip",
    
    # Packaging and container operations
    "wrap", "unwrap", "pack", "unpack", "fill", "empty", "pour", 
    "spill", "sprinkle", "spread", "dip", "soak", "immerse", "scoop",
    
    # Cleaning actions
    "wash", "clean", "wipe", "dry", "brush",
    
    # Cutting actions
    "cut", "slice", "chop", "dice", "peel", "grate", "crush", "grind", "crack", "break",
    
    # Mixing actions
    "mix", "stir", "whisk", "beat", "knead", "roll", "shape", "mold",
    
    # Assembly actions
    "assemble", "disassemble", "attach", "detach", "connect", "disconnect", 
    "plug in", "unplug", "fix", "repair",
    
    # Electronic device operations
    "switch on", "switch off", "adjust", "tune", "set", "reset", "use",
    
    # Destructive actions
    "tear", "rip", "crack", "split",
    
    # Marking and creative actions
    "write", "write on", "draw on", "mark", "paint", "color", "erase", 
    "scan", "photograph", "record",
    
    # Usage actions
    "play", "operate", "control", "type",
    
    # Wearing actions
    "wear", "try on", "take off",
    
    # Eating actions
    "eat", "bite", "chew", "swallow", "drink", "sip",
    
    # Information consumption actions
    "read", "browse", "scroll", "click", "swipe", "pinch", "zoom"
]

object_class_list = [
    # Tableware and kitchen items
    "cup", "glass", "bottle", "bowl", "plate", "pan", "pot", "knife", "fork", 
    "spoon", "spatula", "can",
    
    # Office and study supplies
    "book", "paper", "pen", "pencil", "phone", "laptop", "computer", "keyboard", 
    "mouse", "remote",
    
    # Furniture and household items
    "table", "chair", "sofa", "bed", "door", "window", "mirror", "TV", "screen",
    
    # Containers and storage items
    "box", "bag", "backpack", "wallet",
    
    # Small items
    "key", "card", "clock", "watch", "camera", "scissors", "broom", "towel", "cloth",
    
    # Sports
    'bat', 'racket',

    # Entertainment and toys
    "ball", "toy", "instrument", 
    
    # Tools and equipment
    "tool", "toothbrush", "hairbrush",
    
    # Clothing and accessories
    "shirt", "pants", "shoe", "sock", "hat", "glasses", "umbrella", 
    
    # Food and beverages
    "food", "fruit", "vegetable", "bread", "meat", "cake", "cookie",
    
    # Living beings
    "human", "animal",
    
    # Plants
    "plant", "flower", "tree",
    
    # Special marker
    "unknown", "None"  # Indicates no clear object interaction
]

pronouns = ['they', 'their', 'them', 'he', 'his', 'him', 'she', 'her', 'hers']

color_words = [
            "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown", 
            "black", "white", "gray", "grey", "violet", "indigo", "teal", "turquoise", 
            "maroon", "navy", "olive", "silver", "gold", "bronze", "beige", "tan", 
            "magenta", "cyan", "aqua", "crimson", "lavender", "mauve", "amber", 
            "azure", "burgundy", "coral", "cream", "emerald", "fuchsia", "khaki",
            "lime", "mustard", "ochre", "peach", "plum", "rose", "rust", "salmon",
            "scarlet", "slate", "taupe", "ultramarine", "umber", "vermilion"
        ]

action_classes = ", ".join(action_class_list)
object_classes = ", ".join(object_class_list)


selected_actions = {
    'watering plants', 'golf chipping', 'golf driving', 'golf putting', 'playing tennis',
    'folding clothes', 'folding napkins', 'carving pumpkin', 'blowing leaves', 'planting trees',
    'trimming trees', 'chopping wood', 'climbing tree', 'decorating the christmas tree',
    'egg hunting', 'mowing lawn',

    'bending metal', 'blasting sand', 'building cabinet', 'building shed', 'changing oil',
    'changing wheel', 'checking tires', 'plastering', 'pumping gas', 'sanding floor',
    'sharpening knives', 'sharpening pencil', 'welding'

    # ── Yard / gardening ───────────────────────────────────────────────
    'watering plants', 'blowing leaves', 'raking leaves', 'shoveling snow',
    'mowing lawn', 'digging', 'gardening',

    # ── Household cleaning & chores (object‑based) ────────────────────
    'vacuuming floor', 'sweeping floor', 'mopping floor',
    'folding clothes', 'folding napkins', 'washing dishes', 'ironing',

    # ── DIY / construction & hand tools ────────────────────────────────
    'painting fence', 'painting wall', 'painting furniture',
    'drilling wood', 'using power drill', 'using circular saw',
    'hammering nail', 'hammering', 'sawing wood', 'chopping wood',
    'building cabinet', 'construction worker',
    'carrying heavy objects', 'moving furniture',
    'carving pumpkin',

    # ── Musical instruments (full‑body framing typical) ────────────────
    'playing guitar', 'playing ukulele', 'playing banjo', 'playing lute',
    'playing drums', 'playing accordion',
    'playing double bass', 'playing cello',

    # ── Racket / bat / club / ball sports ──────────────────────────────
    'playing tennis', 'playing badminton',
    'playing baseball', 'playing cricket',
    'golf driving', 'golf putting', 'golf chipping',
    'bowling', 'throwing discus', 'throwing ball',

    # ── Boards / boats / paddles / wheels ──────────────────────────────
    'skateboarding', 'snowboarding', 'surfing water', 'windsurfing',
    'standup paddleboarding', 'kayaking', 'rowing boat',
    'cross-country skiing',
    'riding a bike', 'riding scooter',
    'pushing car', 'pushing wheelchair', 'pushing cart',

    # ── Rope / hoop props ──────────────────────────────────────────────
    'jumping rope', 'hula hooping',

    # ── Person‑to‑person physical interaction ─────────────────────────
    'wrestling', 'hugging', 'handshaking',
    'helping child with homework',  # full‑body for both + direct contact
    'performing CPR'                # body‑to‑body contact
}