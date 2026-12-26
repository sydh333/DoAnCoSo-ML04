FEATURE_LABELS = {
    "cap-shape": "Hình dạng mũ",
    "cap-surface": "Bề mặt mũ",
    "cap-color": "Màu mũ",
    "bruises": "Vết thâm khi chạm",
    "odor": "Mùi",
    "gill-attachment": "Cách gắn phiến mang",
    "gill-spacing": "Khoảng cách phiến mang",
    "gill-size": "Kích thước phiến mang",
    "gill-color": "Màu phiến mang",
    "stalk-shape": "Hình dạng thân",
    "stalk-root": "Gốc thân",
    "stalk-surface-above-ring": "Bề mặt thân trên vòng",
    "stalk-surface-below-ring": "Bề mặt thân dưới vòng",
    "stalk-color-above-ring": "Màu thân trên vòng",
    "stalk-color-below-ring": "Màu thân dưới vòng",
    "veil-type": "Loại màn (hằng số 'p')",
    "veil-color": "Màu màn",
    "ring-number": "Số vòng",
    "ring-type": "Kiểu vòng",
    "spore-print-color": "Màu bào tử",
    "population": "Mật độ quần thể",
    "habitat": "Môi trường sống",
}

VALUE_LABELS = {
    "cap-shape": {
        "b": "bell (chuông)", "c": "conical (hình nón)", "f": "flat (phẳng)",
        "k": "knobbed (có núm)", "s": "sunken (lõm)", "x": "convex (lồi)",
    },
    "cap-surface": {
        "f": "fibrous (xơ)", "g": "grooves (rãnh)", "s": "smooth (mịn)", "y": "scaly (vảy)",
    },
    "cap-color": {
        "b": "buff (vàng nâu nhạt)", "c": "cinnamon (quế)", "e": "red (đỏ)",
        "g": "gray (xám)", "n": "brown (nâu)", "p": "pink (hồng)",
        "r": "green (xanh lá)", "u": "purple (tím)", "w": "white (trắng)", "y": "yellow (vàng)",
    },
    "bruises": {"f": "no (không)", "t": "bruises (có thâm)"},
    "odor": {
        "a": "almond (hạnh nhân)", "c": "creosote (hắc ín)", "f": "foul (hôi)",
        "l": "anise (hồi)", "m": "musty (mốc)", "n": "none (không mùi)",
        "p": "pungent (hăng)", "s": "spicy (cay)", "y": "fishy (tanh)",
    },
    "gill-attachment": {"a": "attached (dính)", "f": "free (tự do)"},
    "gill-spacing": {"c": "close (khít)", "w": "crowded (dày)"},
    "gill-size": {"b": "broad (rộng)", "n": "narrow (hẹp)"},
    "gill-color": {
        "b": "buff (vàng nâu nhạt)", "e": "red (đỏ)", "g": "gray (xám)",
        "h": "chocolate (sô-cô-la)", "k": "black (đen)", "n": "brown (nâu)",
        "o": "orange (cam)", "p": "pink (hồng)", "r": "green (xanh lá)",
        "u": "purple (tím)", "w": "white (trắng)", "y": "yellow (vàng)",
    },
    "stalk-shape": {"e": "enlarging (phình to)", "t": "tapering (thon nhỏ)"},
    "stalk-root": {
        "Unknown": "Unknown (thiếu '?')", "b": "bulbous (phình củ)",
        "c": "club (chùy)", "e": "equal (đều)", "r": "rooted (có rễ)",
    },
    "stalk-surface-above-ring": {
        "f": "fibrous (xơ)", "k": "silky (mượt như lụa)", "s": "smooth (mịn)", "y": "scaly (vảy)",
    },
    "stalk-surface-below-ring": {
        "f": "fibrous (xơ)", "k": "silky (mượt như lụa)", "s": "smooth (mịn)", "y": "scaly (vảy)",
    },
    "stalk-color-above-ring": {
        "b": "buff (vàng nâu nhạt)", "c": "cinnamon (quế)", "e": "red (đỏ)",
        "g": "gray (xám)", "n": "brown (nâu)", "o": "orange (cam)",
        "p": "pink (hồng)", "w": "white (trắng)", "y": "yellow (vàng)",
    },
    "stalk-color-below-ring": {
        "b": "buff (vàng nâu nhạt)", "c": "cinnamon (quế)", "e": "red (đỏ)",
        "g": "gray (xám)", "n": "brown (nâu)", "o": "orange (cam)",
        "p": "pink (hồng)", "w": "white (trắng)", "y": "yellow (vàng)",
    },
    "veil-type": {"p": "partial (một phần)"},
    "veil-color": {"n": "brown (nâu)", "o": "orange (cam)", "w": "white (trắng)", "y": "yellow (vàng)"},
    "ring-number": {"n": "none (không)", "o": "one (một)", "t": "two (hai)"},
    "ring-type": {
        "e": "evanescent (mờ dần)", "f": "flaring (loe)", "l": "large (lớn)",
        "n": "none (không)", "p": "pendant (rủ)",
    },
    "spore-print-color": {
        "b": "buff (vàng nâu nhạt)", "h": "chocolate (sô-cô-la)", "k": "black (đen)",
        "n": "brown (nâu)", "o": "orange (cam)", "r": "green (xanh lá)",
        "u": "purple (tím)", "w": "white (trắng)", "y": "yellow (vàng)",
    },
    "population": {
        "a": "abundant (dồi dào)", "c": "clustered (tụ cụm)", "n": "numerous (nhiều)",
        "s": "scattered (rải rác)", "v": "several (vài cây)", "y": "solitary (đơn lẻ)",
    },
    "habitat": {
        "d": "woods (rừng)", "g": "grasses (bãi cỏ)", "l": "leaves (lá rụng)",
        "m": "meadows (đồng cỏ)", "p": "paths (lối đi)", "u": "urban (đô thị)", "w": "waste (đất hoang)",
    },
}


def feature_label(feature: str) -> str:
    return f"{feature} ({FEATURE_LABELS[feature]})" if feature in FEATURE_LABELS else feature


def format_option(feature: str, value: str) -> str:
    label = VALUE_LABELS.get(feature, {}).get(value)
    return f"{value} — {label}" if label else value