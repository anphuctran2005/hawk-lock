//! Offline Vietnamese (accented & unaccented) -> English query normalizer for HawkLock.
//!
//! Translates everyday Vietnamese object, animal, color, and material descriptions into
//! concise English prompts so both Stage 1 (OpenImagesV7/COCO) and Stage 2 (MobileCLIP2)
//! understand Vietnamese queries with zero extra model weight or latency.

/// Translates a user query into normalized English for detector + CLIP matching.
/// English queries pass through cleanly unchanged.
pub fn translate_query_to_english(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let lower = trimmed.to_lowercase();
    if lower == "*" || lower == "all" || lower == "tất cả" || lower == "tat ca" {
        return "all".to_string();
    }

    // Step 1: Disambiguate accented Vietnamese words whose unaccented forms collide.
    let mut s = lower;
    let accented_phrases: &[(&str, &str)] = &[
        ("đèn bàn", " desk lamp "),
        ("đèn pin", " flashlight "),
        ("đèn ngủ", " lamp "),
        ("đèn", " lamp "),
        ("màu đen", " black "),
        ("đen", " black "),
        ("bàn phím", " keyboard "),
        ("bàn ăn", " dining table "),
        ("cái bàn", " table "),
        ("bàn", " table "),
        ("ví tiền", " wallet "),
        ("cái ví", " wallet "),
        ("ví", " wallet "),
        ("bóp", " wallet "),
        ("mũ bảo hiểm", " helmet "),
        ("nón bảo hiểm", " helmet "),
        ("cái mũ", " hat "),
        ("mũ", " hat "),
        ("nón", " hat "),
        ("cốc", " cup "),
        ("ly nước", " cup "),
        ("cái ly", " cup "),
        ("tách", " cup "),
        ("kính râm", " sunglasses "),
        ("kính mắt", " glasses "),
        ("mắt kính", " glasses "),
        ("cặp kính", " glasses "),
        ("kính", " glasses "),
        ("giày", " shoe "),
        ("dép", " sandal "),
        ("áo khoác", " jacket "),
        ("áo sơ mi", " shirt "),
        ("áo thun", " shirt "),
        ("áo", " shirt "),
        ("quần", " trousers "),
        ("bút bi", " pen "),
        ("bút chì", " pencil "),
        ("cây bút", " pen "),
        ("bút", " pen "),
        ("sách", " book "),
        ("vở", " notebook "),
        ("kéo", " scissors "),
        ("ghế", " chair "),
        ("giường", " bed "),
        ("gối", " pillow "),
        ("quạt", " fan "),
        ("đồng hồ", " watch "),
        ("túi xách", " handbag "),
        ("ba lô", " backpack "),
        ("balo", " backpack "),
        ("cặp sách", " backpack "),
        ("chìa khóa", " key "),
        ("thùng rác", " waste container "),
        ("bình chữa cháy", " fire extinguisher "),
        ("ổ điện", " power plug "),
        ("ổ cắm", " power plug "),
        ("cục sạc", " charger "),
        ("dây sạc", " cable "),
    ];
    for &(vn, en) in accented_phrases {
        if s.contains(vn) {
            s = s.replace(vn, en);
        }
    }

    // Step 2: Strip remaining Vietnamese diacritics so accented & unaccented inputs match uniformly.
    let mut ascii = strip_vietnamese_diacritics(&s);

    // Step 3: Multi-word phrases (longest first) for unaccented / general Vietnamese.
    let phrases: &[(&str, &str)] = &[
        ("may tinh xach tay", " laptop "),
        ("may tinh bang", " tablet "),
        ("chuot may tinh", " computer mouse "),
        ("thung rac", " waste container "),
        ("binh chua chay", " fire extinguisher "),
        ("o dien", " power plug "),
        ("man hinh may tinh", " computer monitor "),
        ("man hinh", " computer monitor "),
        ("ban phim", " keyboard "),
        ("dien thoai di dong", " mobile phone "),
        ("dien thoai", " mobile phone "),
        ("tai nghe", " headphones "),
        ("chai nuoc", " bottle "),
        ("binh nuoc", " bottle "),
        ("binh giu nhiet", " bottle "),
        ("ly nuoc", " cup "),
        ("coc nuoc", " cup "),
        ("ca phe", " coffee cup "),
        ("mu bao hiem", " helmet "),
        ("non bao hiem", " helmet "),
        ("kinh ram", " sunglasses "),
        ("kinh mat", " glasses "),
        ("mat kinh", " glasses "),
        ("dong ho deo tay", " watch "),
        ("dong ho", " watch "),
        ("tui xach", " handbag "),
        ("ba lo", " backpack "),
        ("cap sach", " backpack "),
        ("chia khoa", " key "),
        ("xe buyt", " bus "),
        ("xe dap", " bicycle "),
        ("xe may", " motorcycle "),
        ("xe hoi", " car "),
        ("xe tai", " truck "),
        ("o to", " car "),
        ("may bay", " airplane "),
        ("tau hoa", " train "),
        ("con meo", " cat "),
        ("con cho", " dog "),
        ("con chim", " bird "),
        ("con ca", " fish "),
        ("con ngua", " horse "),
        ("con bo", " cow "),
        ("xanh duong", " blue "),
        ("xanh nuoc bien", " blue "),
        ("xanh da troi", " blue "),
        ("xanh la cay", " green "),
        ("xanh la", " green "),
        ("xanh luc", " green "),
        ("thuy tinh", " glass "),
        ("trong suot", " clear "),
        ("den ban", " desk lamp "),
        ("ao khoac", " jacket "),
        ("ao thun", " shirt "),
        ("but bi", " pen "),
        ("but chi", " pencil "),
        ("tu lanh", " refrigerator "),
        ("lo vi song", " microwave "),
        ("may anh", " camera "),
        ("cay xanh", " houseplant "),
        ("chau cay", " houseplant "),
        ("bong hoa", " flower "),
        ("qua tao", " apple "),
        ("qua chuoi", " banana "),
        ("qua cam", " orange "),
        ("banh mi", " bread "),
    ];
    for &(vn, en) in phrases {
        if ascii.contains(vn) {
            ascii = ascii.replace(vn, en);
        }
    }

    // Step 4: Token-level translation + strip Vietnamese filler words + reorder adjectives before nouns.
    let mut adjectives = Vec::new();
    let mut nouns = Vec::new();

    for raw_tok in ascii
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| !t.is_empty())
    {
        // Drop Vietnamese classifier / filler words.
        if matches!(
            raw_tok,
            "cai" | "chiec" | "con" | "mot" | "mau" | "dang" | "o" | "ben" | "trong" | "cua" | "nay" | "kia"
        ) {
            continue;
        }

        let mapped = match raw_tok {
            // Colors & materials (adjectives)
            "do" => "red",
            "xanh" => "blue",
            "vang" => "yellow",
            "den" => "black",
            "trang" => "white",
            "xam" => "gray",
            "nau" => "brown",
            "hong" => "pink",
            "tim" => "purple",
            "cam" => "orange",
            "bac" => "silver",
            "nhua" => "plastic",
            "go" => "wooden",
            "lon" | "to" => "large",
            "nho" | "be" => "small",
            // Common nouns
            "chai" | "binh" => "bottle",
            "coc" | "ly" | "tach" => "cup",
            "chuot" => "mouse",
            "meo" => "cat",
            "cho" => "dog",
            "chim" => "bird",
            "nguoi" => "person",
            "ghe" => "chair",
            "ban" => "table",
            "sach" => "book",
            "vo" => "notebook",
            "giay" => "shoe",
            "dep" => "sandal",
            "ao" => "shirt",
            "quan" => "trousers",
            "mu" | "non" => "hat",
            "kinh" => "glasses",
            "vi" | "bop" => "wallet",
            "but" => "pen",
            "keo" => "scissors",
            "quat" => "fan",
            "tui" => "bag",
            "balo" => "backpack",
            "loa" => "speaker",
            "tivi" => "television",
            "hoa" => "flower",
            "cay" => "plant",
            "bat" | "chen" => "bowl",
            "dia" => "plate",
            "thia" | "muong" => "spoon",
            "nia" => "fork",
            "dao" => "knife",
            "o" | "du" => "umbrella",
            other => other,
        };

        let is_adj = matches!(
            mapped,
            "red"
                | "blue"
                | "green"
                | "yellow"
                | "black"
                | "white"
                | "gray"
                | "grey"
                | "brown"
                | "pink"
                | "purple"
                | "orange"
                | "silver"
                | "gold"
                | "dark"
                | "light"
                | "plastic"
                | "glass"
                | "wooden"
                | "metal"
                | "clear"
                | "large"
                | "small"
        );

        if is_adj {
            adjectives.push(mapped);
        } else {
            nouns.push(mapped);
        }
    }

    adjectives.extend(nouns);
    let result = adjectives.join(" ");
    if result.is_empty() {
        trimmed.to_string()
    } else {
        result
    }
}

/// Converts Vietnamese accented characters into plain ASCII letters.
pub fn strip_vietnamese_diacritics(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let mapped = match ch {
            'à' | 'á' | 'ạ' | 'ả' | 'ã' | 'â' | 'ầ' | 'ấ' | 'ậ' | 'ẩ' | 'ẫ' | 'ă' | 'ằ' | 'ắ'
            | 'ặ' | 'ẳ' | 'ẵ' => 'a',
            'À' | 'Á' | 'Ạ' | 'Ả' | 'Ã' | 'Â' | 'Ầ' | 'Ấ' | 'Ậ' | 'Ẩ' | 'Ẫ' | 'Ă' | 'Ằ' | 'Ắ'
            | 'Ặ' | 'Ẳ' | 'Ẵ' => 'A',
            'è' | 'é' | 'ẹ' | 'ẻ' | 'ẽ' | 'ê' | 'ề' | 'ế' | 'ệ' | 'ể' | 'ễ' => 'e',
            'È' | 'É' | 'Ẹ' | 'Ẻ' | 'Ẽ' | 'Ê' | 'Ề' | 'Ế' | 'Ệ' | 'Ể' | 'Ễ' => 'E',
            'ì' | 'í' | 'ị' | 'ỉ' | 'ĩ' => 'i',
            'Ì' | 'Í' | 'Ị' | 'Ỉ' | 'Ĩ' => 'I',
            'ò' | 'ó' | 'ọ' | 'ỏ' | 'õ' | 'ô' | 'ồ' | 'ố' | 'ộ' | 'ổ' | 'ỗ' | 'ơ' | 'ờ' | 'ớ'
            | 'ợ' | 'ở' | 'ỡ' => 'o',
            'Ò' | 'Ó' | 'Ọ' | 'Ỏ' | 'Õ' | 'Ô' | 'Ồ' | 'Ố' | 'Ộ' | 'Ổ' | 'Ỗ' | 'Ơ' | 'Ờ' | 'Ớ'
            | 'Ợ' | 'Ở' | 'Ỡ' => 'O',
            'ù' | 'ú' | 'ụ' | 'ủ' | 'ũ' | 'ư' | 'ừ' | 'ứ' | 'ự' | 'ử' | 'ữ' => 'u',
            'Ù' | 'Ú' | 'Ụ' | 'Ủ' | 'Ũ' | 'Ư' | 'Ừ' | 'Ứ' | 'Ự' | 'Ử' | 'Ữ' => 'U',
            'ỳ' | 'ý' | 'ỵ' | 'ỷ' | 'ỹ' => 'y',
            'Ỳ' | 'Ý' | 'Ỵ' | 'Ỷ' | 'Ỹ' => 'Y',
            'đ' => 'd',
            'Đ' => 'D',
            other => other,
        };
        out.push(mapped);
    }
    out
}
