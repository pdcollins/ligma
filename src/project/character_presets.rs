//! Static Stage 1 & Stage 2 shot blueprints for Character Consistency Studio.

use super::character_dataset::{
    CharacterDomainPreset, CharacterPackSize, CharacterShotCategory, CharacterShotSpec,
    CharacterStage,
};

/// Minimum configurable Stage 2 dataset shot count in the Simple UI slider.
pub const MIN_STAGE2_SHOT_COUNT: usize = 8;
/// Maximum configurable Stage 2 dataset shot count in the Simple UI slider (beyond ~60 synthetic
/// shots, likeness dilution and diminishing returns outweigh additional pose variety).
pub const MAX_STAGE2_SHOT_COUNT: usize = 64;
/// Hard safety bounds for Advanced JSON `custom_shot_count` overrides.
pub const MIN_STAGE2_SHOT_COUNT_OVERRIDE: usize = 1;
pub const MAX_STAGE2_SHOT_COUNT_OVERRIDE: usize = 128;
/// Maximum `candidates_per_shot` (Best-of-K) allowed in the Simple UI slider vs. Advanced JSON.
pub const SIMPLE_MAX_CANDIDATES_PER_SHOT: u32 = 8;
pub const MAX_CANDIDATES_PER_SHOT: u32 = 32;
/// Default Stage 2 shot count when `CharacterPackSize::Custom` is selected.
pub const DEFAULT_CUSTOM_STAGE2_SHOTS: u32 = 40;

struct ShotBlueprint {
    id: &'static str,
    stage: CharacterStage,
    category: CharacterShotCategory,
    label: &'static str,
    prompt_body: &'static str,
    caption_template: &'static str,
    outfit_hint: &'static str,
    width: u32,
    height: u32,
    seed: u64,
    expected_yaw: &'static str,
}

const STAGE1_ANCHORS: &[ShotBlueprint] = &[
    ShotBlueprint {
        id: "s1-front",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Anchor,
        label: "Anchor: Front Neutral",
        prompt_body: "Clean straight-on front head-and-shoulders studio portrait facing directly toward the camera with a calm neutral expression, {outfit}, even softbox studio lighting against a clean light-gray seamless backdrop, sharp 85mm lens focus.",
        caption_template: "{trigger}, straight-on front head-and-shoulders studio portrait, neutral expression, {outfit}, even softbox lighting, neutral light-gray studio backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 1024,
        height: 1024,
        seed: 101,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s1-3q-left",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Anchor,
        label: "Anchor: 3/4 Left Studio",
        prompt_body: "Clean three-quarter left studio portrait with head and shoulders turned 35 degrees to the left, calm relaxed expression, {outfit}, soft balanced studio lighting against a clean neutral gray seamless backdrop, 85mm lens.",
        caption_template: "{trigger}, three-quarter left studio portrait, relaxed expression, {outfit}, soft studio lighting, neutral gray backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 896,
        height: 1152,
        seed: 102,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s1-3q-right",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Anchor,
        label: "Anchor: 3/4 Right Studio",
        prompt_body: "Clean three-quarter right studio portrait with head and shoulders turned 35 degrees to the right, calm relaxed expression, {outfit}, soft balanced studio lighting against a clean neutral gray seamless backdrop, 85mm lens.",
        caption_template: "{trigger}, three-quarter right studio portrait, relaxed expression, {outfit}, soft studio lighting, neutral gray backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 896,
        height: 1152,
        seed: 105,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s1-profile",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Profile,
        label: "Anchor: Left Side Profile",
        prompt_body: "Clean left side-profile head-and-shoulders studio portrait turned 90 degrees showing exact nose bridge, brow, chin, and jawline silhouette, neutral expression, {outfit}, soft directional studio light on a clean neutral gray backdrop.",
        caption_template: "{trigger}, left side profile portrait, neutral expression, {outfit}, soft studio lighting, neutral gray backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 896,
        height: 1152,
        seed: 103,
        expected_yaw: "profile_left",
    },
    ShotBlueprint {
        id: "s1-profile-right",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::Profile,
        label: "Anchor: Right Side Profile",
        prompt_body: "Clean right side-profile head-and-shoulders studio portrait turned 90 degrees showing exact nose bridge, brow, chin, and jawline silhouette, neutral expression, {outfit}, soft directional studio light on a clean neutral gray backdrop.",
        caption_template: "{trigger}, right side profile portrait, neutral expression, {outfit}, soft studio lighting, neutral gray backdrop",
        outfit_hint: "wearing a plain fitted dark gray crewneck t-shirt",
        width: 896,
        height: 1152,
        seed: 106,
        expected_yaw: "profile_right",
    },
    ShotBlueprint {
        id: "s1-fullbody",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::FullBody,
        label: "Anchor: Full-Body Front",
        prompt_body: "Full-body head-to-toe studio standing shot facing forward in a relaxed natural stance showing accurate body proportions and posture, {outfit}, even soft studio lighting on a clean neutral gray seamless floor and backdrop.",
        caption_template: "{trigger}, full-body standing studio shot, relaxed forward stance, {outfit}, even studio lighting, neutral gray studio backdrop",
        outfit_hint: "wearing a plain dark t-shirt, fitted straight-leg jeans, and clean sneakers",
        width: 864,
        height: 1536,
        seed: 104,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s1-fullbody-left",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::FullBody,
        label: "Anchor: Full-Body Left Profile",
        prompt_body: "Full-body head-to-toe left side-profile studio standing shot turned 90 degrees to the left showing exact side body silhouette, posture, hair length from the side, and footwear profile, {outfit}, even soft studio lighting on a clean neutral gray seamless floor and backdrop.",
        caption_template: "{trigger}, full-body left side profile standing studio shot, {outfit}, even studio lighting, neutral gray studio backdrop",
        outfit_hint: "wearing a plain dark t-shirt, fitted straight-leg jeans, and clean sneakers",
        width: 864,
        height: 1536,
        seed: 107,
        expected_yaw: "profile_left",
    },
    ShotBlueprint {
        id: "s1-fullbody-right",
        stage: CharacterStage::Stage1Anchor,
        category: CharacterShotCategory::FullBody,
        label: "Anchor: Full-Body Right Profile",
        prompt_body: "Full-body head-to-toe right side-profile studio standing shot turned 90 degrees to the right showing exact side body silhouette, posture, hair length from the side, and footwear profile, {outfit}, even soft studio lighting on a clean neutral gray seamless floor and backdrop.",
        caption_template: "{trigger}, full-body right side profile standing studio shot, {outfit}, even studio lighting, neutral gray studio backdrop",
        outfit_hint: "wearing a plain dark t-shirt, fitted straight-leg jeans, and clean sneakers",
        width: 864,
        height: 1536,
        seed: 108,
        expected_yaw: "profile_right",
    },
];

/// Ordered 32-shot Stage 2 matrix structured so the first 12 form a balanced `Compact12` pack,
/// the first 20 form a balanced `Standard20` pack, and all 32 form `Comprehensive32`.
const STAGE2_BLUEPRINTS: &[ShotBlueprint] = &[
    // --- 1..12: Core Compact12 coverage (close-ups, 3/4s, profile, expressions, lighting, full-body) ---
    ShotBlueprint {
        id: "s2-01",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Window Light Close-Up",
        prompt_body: "Tight head-and-shoulders close-up portrait looking toward camera with a gentle authentic smile, {outfit}, soft directional natural window light from the side, softly blurred warm apartment interior background, 85mm shallow depth of field.",
        caption_template: "{trigger}, tight close-up portrait, gentle smile, {outfit}, soft side window light, warm blurred indoor background",
        outfit_hint: "wearing a ribbed oatmeal knit sweater",
        width: 1024,
        height: 1024,
        seed: 201,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-02",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Golden Hour 3/4 Right",
        prompt_body: "Medium portrait turned three-quarters to the right looking slightly off-camera, relaxed calm expression, {outfit}, warm golden hour sunset rim light along hair and shoulders, sunlit city street bokeh background.",
        caption_template: "{trigger}, medium three-quarter right portrait, looking off-camera, {outfit}, golden hour sunlight rim light, sunlit street background",
        outfit_hint: "wearing an olive canvas field jacket over a white tee",
        width: 896,
        height: 1152,
        seed: 202,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-03",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Candid Laugh Cafe",
        prompt_body: "Waist-up candid shot seated at a wooden coffee shop table mid-laugh with natural crinkled eyes and relaxed posture, {outfit}, warm indoor pendant lamps and daylight through café window.",
        caption_template: "{trigger}, waist-up candid shot seated at cafe table, laughing warmly, {outfit}, warm cafe interior lighting",
        outfit_hint: "wearing a faded indigo denim overshirt",
        width: 1024,
        height: 1024,
        seed: 203,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-04",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Profile,
        label: "Right Profile Overcast",
        prompt_body: "Medium close-up right side profile looking toward the right edge of frame, thoughtful calm expression, {outfit}, soft overcast outdoor daylight along a quiet brick walkway with soft background blur.",
        caption_template: "{trigger}, right side profile portrait, thoughtful expression, {outfit}, soft overcast daylight, brick street background",
        outfit_hint: "wearing a charcoal wool coat with upturned collar",
        width: 896,
        height: 1152,
        seed: 204,
        expected_yaw: "profile_right",
    },
    ShotBlueprint {
        id: "s2-05",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Walking Street",
        prompt_body: "Full-body candid shot walking naturally along a tree-lined urban sidewalk toward camera at a slight angle, relaxed confident stride, {outfit}, crisp afternoon daylight with dappled tree shadows.",
        caption_template: "{trigger}, full-body walking candid shot on city sidewalk, relaxed stride, {outfit}, crisp afternoon sunlight, dappled tree shadows",
        outfit_hint: "wearing a tan trench coat over black trousers and leather boots",
        width: 864,
        height: 1536,
        seed: 205,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-06",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Lighting,
        label: "Evening Neon Moody",
        prompt_body: "Medium portrait at dusk on a rainy downtown sidewalk, serious composed expression looking toward camera, {outfit}, subtle cool cyan and warm amber storefront neon reflections lighting the face.",
        caption_template: "{trigger}, medium portrait at dusk on rainy street, serious expression, {outfit}, cool cyan and warm amber neon lighting",
        outfit_hint: "wearing a matte black zip-up bomber jacket",
        width: 896,
        height: 1152,
        seed: 206,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-07",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "High-Angle Desk Portrait",
        prompt_body: "Waist-up shot captured from a slight high angle looking up toward camera with a focused attentive expression, leaning lightly on a minimalist desk, {outfit}, soft cool daylight in a bright modern studio.",
        caption_template: "{trigger}, slight high-angle waist-up portrait leaning on desk, focused expression, {outfit}, bright minimalist studio daylight",
        outfit_hint: "wearing a crisp light-blue button-down shirt with rolled sleeves",
        width: 1024,
        height: 1024,
        seed: 207,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-08",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Park Seated",
        prompt_body: "Full-body wide environmental shot seated casually on a wooden park bench angled slightly to the left, relaxed posture looking toward camera, {outfit}, soft late-afternoon park greenery and warm sun.",
        caption_template: "{trigger}, full-body shot seated casually on wooden park bench, relaxed posture, {outfit}, late-afternoon park sunlight",
        outfit_hint: "wearing a forest green hoodie, khaki chinos, and white canvas sneakers",
        width: 1280,
        height: 960,
        seed: 208,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-09",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Low-Angle Dramatic Rim",
        prompt_body: "Close-up portrait photographed from a subtle low angle with determined calm gaze, {outfit}, moody warm key light on one side and crisp rim light separating hair from a dark textured backdrop.",
        caption_template: "{trigger}, subtle low-angle close-up portrait, determined gaze, {outfit}, dramatic side key light and rim light, dark studio background",
        outfit_hint: "wearing a tailored navy blazer over a dark turtleneck",
        width: 896,
        height: 1152,
        seed: 209,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-10",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "Over-Shoulder Look Back",
        prompt_body: "Waist-up shot from behind at a three-quarter rear angle glancing back over one shoulder toward camera with a soft subtle smile, {outfit}, sunlit stone terrace and coastal haze behind.",
        caption_template: "{trigger}, waist-up over-the-shoulder glance back toward camera, subtle smile, {outfit}, bright coastal terrace sunlight",
        outfit_hint: "wearing a relaxed cream linen shirt",
        width: 896,
        height: 1152,
        seed: 210,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-11",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Overcast Outdoor Front",
        prompt_body: "Medium chest-up portrait facing camera with a natural relaxed neutral expression, {outfit}, even diffused overcast daylight outdoors in front of weathered concrete architecture.",
        caption_template: "{trigger}, medium front portrait, neutral expression, {outfit}, diffused overcast daylight, concrete architectural background",
        outfit_hint: "wearing a burgundy crewneck sweatshirt",
        width: 1024,
        height: 1024,
        seed: 211,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-12",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Waterfront Stride",
        prompt_body: "Full-body horizontal lifestyle shot walking along a breezy wooden boardwalk beside calm water, mid-step turned three-quarters right, natural expression, {outfit}, clear morning coastal sunlight.",
        caption_template: "{trigger}, full-body horizontal shot walking along wooden waterfront boardwalk, {outfit}, bright morning coastal sunlight",
        outfit_hint: "wearing a lightweight slate windbreaker, dark joggers, and running shoes",
        width: 1440,
        height: 864,
        seed: 212,
        expected_yaw: "three_quarter_right",
    },
    // --- 13..20: Standard20 expansion ---
    ShotBlueprint {
        id: "s2-13",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Thoughtful 3/4 Left Close-Up",
        prompt_body: "Tight close-up turned three-quarters left looking thoughtfully downward and slightly off-frame, relaxed lips, {outfit}, soft warm tungsten lamp light in a quiet wooden library.",
        caption_template: "{trigger}, tight three-quarter left close-up looking down thoughtfully, {outfit}, warm tungsten lamp light, wooden library background",
        outfit_hint: "wearing a textured brown herringbone jacket",
        width: 1024,
        height: 1024,
        seed: 213,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-14",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Curious Raised-Brow Front",
        prompt_body: "Head-and-shoulders front portrait with a slightly inquisitive expression and subtle half-smile, {outfit}, bright airy daylight inside a glass conservatory with soft green foliage behind.",
        caption_template: "{trigger}, head-and-shoulders front portrait, inquisitive half-smile, {outfit}, airy greenhouse daylight, soft foliage background",
        outfit_hint: "wearing a soft sage green cotton polo",
        width: 896,
        height: 1152,
        seed: 214,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-15",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Profile,
        label: "Left Profile Golden Backlight",
        prompt_body: "Medium close-up pure left side profile silhouetted gently against warm golden afternoon backlight with soft fill on the cheek, calm serene expression, {outfit}, open sunlit meadow backdrop.",
        caption_template: "{trigger}, left side profile portrait, serene expression, {outfit}, warm golden afternoon backlight, sunlit meadow background",
        outfit_hint: "wearing a charcoal knitted cardigan",
        width: 1024,
        height: 1024,
        seed: 215,
        expected_yaw: "profile_left",
    },
    ShotBlueprint {
        id: "s2-16",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "Arms Folded Studio Editorial",
        prompt_body: "Waist-up three-quarter right editorial portrait standing relaxed with arms lightly folded, confident poised expression facing camera, {outfit}, crisp softbox key light against a warm beige plaster wall.",
        caption_template: "{trigger}, waist-up editorial portrait with arms lightly folded, confident expression, {outfit}, softbox key light, warm plaster wall",
        outfit_hint: "wearing a minimalist black tailored vest over a white shirt",
        width: 896,
        height: 1152,
        seed: 216,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-17",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Lighting,
        label: "Hard Sun Architectural Shadow",
        prompt_body: "Medium portrait outdoors in crisp direct mid-afternoon sunlight casting clean geometric architectural shadows across the wall behind, slight squint and relaxed expression, {outfit}.",
        caption_template: "{trigger}, medium portrait in crisp direct afternoon sunlight, clean architectural shadows, {outfit}, concrete wall background",
        outfit_hint: "wearing a white heavy cotton tee and subtle silver chain",
        width: 896,
        height: 1152,
        seed: 217,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-18",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Leaning Wall",
        prompt_body: "Full-body standing portrait leaning casually with one shoulder against a textured brick courtyard wall, hands relaxed in pockets, looking toward camera, {outfit}, soft late-morning outdoor light.",
        caption_template: "{trigger}, full-body portrait leaning casually against brick courtyard wall, hands in pockets, {outfit}, soft morning outdoor light",
        outfit_hint: "wearing a washed black denim jacket, grey tee, dark jeans, and suede boots",
        width: 864,
        height: 1536,
        seed: 218,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-19",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Action,
        label: "Waist-Up Coffee Cup Stroll",
        prompt_body: "Candid waist-up mid-motion shot holding a paper coffee cup while walking past shop windows, looking slightly left with a natural relaxed expression, {outfit}, cool morning city light.",
        caption_template: "{trigger}, candid waist-up shot holding coffee cup walking past shop windows, {outfit}, cool morning street light",
        outfit_hint: "wearing a camel wool overcoat and knit scarf",
        width: 1152,
        height: 896,
        seed: 219,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-20",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Warm Fireplace Evening",
        prompt_body: "Medium portrait seated indoors in cozy warm low-key evening light from a nearby hearth and table lamp, calm gentle smile facing three-quarters right, {outfit}, soft dark living room background.",
        caption_template: "{trigger}, medium portrait seated indoors in warm low-key evening light, gentle smile, {outfit}, cozy dark living room background",
        outfit_hint: "wearing a rust-colored chunky knit sweater",
        width: 1024,
        height: 1024,
        seed: 220,
        expected_yaw: "three_quarter_right",
    },
    // --- 21..32: Comprehensive32 expansion ---
    ShotBlueprint {
        id: "s2-21",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Blue Hour Twilight Close-Up",
        prompt_body: "Close-up portrait outdoors during cool blue-hour twilight with distant warm streetlights glowing softly behind, calm reflective expression, {outfit}, crisp shallow depth of field.",
        caption_template: "{trigger}, close-up outdoor portrait during blue-hour twilight, distant warm streetlights, calm expression, {outfit}",
        outfit_hint: "wearing a dark navy quilted puffer vest over a grey long-sleeve",
        width: 896,
        height: 1152,
        seed: 221,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-22",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Focused Reading Profile-3/4",
        prompt_body: "Medium waist-up candid shot angled three-quarters left while reading a hardcover book at a sunlit window seat, absorbed calm expression, {outfit}, soft natural morning daylight.",
        caption_template: "{trigger}, waist-up candid three-quarter left shot reading a book at a sunlit window seat, {outfit}, soft morning daylight",
        outfit_hint: "wearing a soft heather-grey fleece pullover",
        width: 1152,
        height: 896,
        seed: 222,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-23",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Staircase Ascent",
        prompt_body: "Full-body environmental shot captured from a slight low angle walking up wide stone museum steps turned three-quarters right, natural poised stride, {outfit}, bright diffused daylight.",
        caption_template: "{trigger}, full-body low-angle shot walking up wide stone steps, {outfit}, bright diffused outdoor daylight",
        outfit_hint: "wearing a structured charcoal blazer, white tee, tailored trousers, and loafers",
        width: 864,
        height: 1536,
        seed: 223,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-24",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Lighting,
        label: "Overhead Subway Fluorescent",
        prompt_body: "Medium portrait standing inside a clean tiled transit station under cool overhead fluorescent lighting, candid unposed expression looking slightly off-camera, {outfit}, shallow background blur.",
        caption_template: "{trigger}, medium candid portrait in tiled transit station, cool overhead fluorescent light, {outfit}",
        outfit_hint: "wearing a dark olive parka with hood down",
        width: 896,
        height: 1152,
        seed: 224,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-25",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Profile,
        label: "Right Profile Studio Rim",
        prompt_body: "Clean right side-profile head-and-shoulders portrait illuminated by crisp side key light and subtle rim light on a dark slate studio background, composed expression, {outfit}.",
        caption_template: "{trigger}, right side profile studio portrait, crisp side key light and rim light, dark slate background, {outfit}",
        outfit_hint: "wearing a simple black mock-neck sweater",
        width: 1024,
        height: 1024,
        seed: 225,
        expected_yaw: "profile_right",
    },
    ShotBlueprint {
        id: "s2-26",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Action,
        label: "Waist-Up Adjusting Jacket",
        prompt_body: "Dynamic waist-up candid shot adjusting jacket collar while stepping out of a doorway into bright morning sunlight, slight natural smile, {outfit}, crisp urban street bokeh.",
        caption_template: "{trigger}, candid waist-up shot adjusting jacket collar in doorway, slight smile, {outfit}, bright morning sunlight",
        outfit_hint: "wearing a cognac leather jacket over a dark grey tee",
        width: 896,
        height: 1152,
        seed: 226,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-27",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::CloseUp,
        label: "Warm Smile 3/4 Right Close-Up",
        prompt_body: "Tight head-and-shoulders close-up turned three-quarters right with a bright genuine smile and sparkling eyes, {outfit}, soft outdoor shaded porch light with warm sunlit garden behind.",
        caption_template: "{trigger}, tight three-quarter right close-up with bright genuine smile, {outfit}, shaded porch light, sunlit garden bokeh",
        outfit_hint: "wearing a soft terracotta cotton crewneck",
        width: 1024,
        height: 1024,
        seed: 227,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-28",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Rooftop Horizon",
        prompt_body: "Full-body wide cinematic shot standing near a concrete rooftop parapet overlooking a sunlit city skyline at golden hour, turned three-quarters left looking out over the view, {outfit}.",
        caption_template: "{trigger}, full-body wide shot standing on concrete rooftop at golden hour, city skyline behind, {outfit}",
        outfit_hint: "wearing an oversized sand hoodie, dark utility pants, and trail sneakers",
        width: 1440,
        height: 864,
        seed: 228,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-29",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::WaistUp,
        label: "Kitchen Morning Candid",
        prompt_body: "Waist-up candid indoor portrait leaning against a sunlit minimalist kitchen counter holding a ceramic mug, relaxed warm expression facing camera, {outfit}, airy morning window light.",
        caption_template: "{trigger}, waist-up candid indoor portrait leaning on kitchen counter with ceramic mug, {outfit}, bright morning window light",
        outfit_hint: "wearing a relaxed striped cotton long-sleeve shirt",
        width: 1024,
        height: 1024,
        seed: 229,
        expected_yaw: "front",
    },
    ShotBlueprint {
        id: "s2-30",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::Expression,
        label: "Serious Low-Key 3/4 Left",
        prompt_body: "Medium close-up turned three-quarters left with intense calm focus and brows slightly knitted, {outfit}, classic Rembrandt triangle studio lighting on a muted dark charcoal backdrop.",
        caption_template: "{trigger}, medium three-quarter left portrait, serious focused expression, {outfit}, Rembrandt studio lighting, dark charcoal backdrop",
        outfit_hint: "wearing a dark slate collared overshirt",
        width: 896,
        height: 1152,
        seed: 230,
        expected_yaw: "three_quarter_left",
    },
    ShotBlueprint {
        id: "s2-31",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::FullBody,
        label: "Full-Body Alleyway Back-Turn",
        prompt_body: "Full-body shot walking away along a quiet cobblestone lane and turning three-quarters back toward camera with a relaxed expression, {outfit}, warm late-afternoon side light.",
        caption_template: "{trigger}, full-body shot on cobblestone lane turning back toward camera, {outfit}, warm late-afternoon side light",
        outfit_hint: "wearing a dark waxed canvas chore coat, raw denim jeans, and work boots",
        width: 864,
        height: 1536,
        seed: 231,
        expected_yaw: "three_quarter_right",
    },
    ShotBlueprint {
        id: "s2-32",
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::MediumPortrait,
        label: "Bright High-Key Studio Front",
        prompt_body: "Medium head-and-shoulders high-key studio portrait facing directly forward with an approachable open expression, {outfit}, bright wraparound white studio softbox lighting on clean off-white background.",
        caption_template: "{trigger}, high-key front studio portrait, approachable expression, {outfit}, bright wraparound softbox lighting, off-white background",
        outfit_hint: "wearing a soft powder-blue crewneck knit sweater",
        width: 1024,
        height: 1024,
        seed: 232,
        expected_yaw: "front",
    },
];

fn blueprint_to_spec(bp: &ShotBlueprint) -> CharacterShotSpec {
    // Always preserve the default `outfit_hint` even when `keep_signature_outfit` is enabled
    // (`effective_outfit_phrase` and `build_anti_bleed_caption` honor `keep_signature_outfit`
    // dynamically, so toggling it off later retains rich varied wardrobes).
    CharacterShotSpec {
        id: bp.id.to_owned(),
        stage: bp.stage,
        category: bp.category,
        label: bp.label.to_owned(),
        enabled: true,
        prompt_body: bp.prompt_body.to_owned(),
        caption_template: bp.caption_template.to_owned(),
        outfit_hint: bp.outfit_hint.to_owned(),
        width: bp.width,
        height: bp.height,
        seed: bp.seed,
        expected_yaw: bp.expected_yaw.to_owned(),
        concept_tag_ids: Vec::new(),
    }
}

struct ProceduralSlotTemplate {
    category: CharacterShotCategory,
    framing_label: &'static str,
    framing_prompt: &'static str,
    framing_caption: &'static str,
    expected_yaw: &'static str,
    yaw_prompt: &'static str,
    yaw_caption: &'static str,
    width: u32,
    height: u32,
    is_full_body: bool,
}

const PROCEDURAL_SLOT_CYCLE: &[ProceduralSlotTemplate] = &[
    ProceduralSlotTemplate {
        category: CharacterShotCategory::CloseUp,
        framing_label: "Close-Up",
        framing_prompt: "Tight head-and-shoulders close-up portrait",
        framing_caption: "tight close-up portrait",
        expected_yaw: "front",
        yaw_prompt: "facing directly toward camera",
        yaw_caption: "front view",
        width: 1024,
        height: 1024,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::FullBody,
        framing_label: "Full-Body 3/4 L",
        framing_prompt: "Full-body head-to-toe candid photograph",
        framing_caption: "full-body candid shot",
        expected_yaw: "three_quarter_left",
        yaw_prompt: "turned three-quarters to the left in a natural stride",
        yaw_caption: "three-quarter left view",
        width: 864,
        height: 1536,
        is_full_body: true,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::MediumPortrait,
        framing_label: "Portrait 3/4 R",
        framing_prompt: "Medium chest-up portrait photograph",
        framing_caption: "medium portrait",
        expected_yaw: "three_quarter_right",
        yaw_prompt: "angled three-quarters to the right looking slightly off-camera",
        yaw_caption: "three-quarter right view",
        width: 896,
        height: 1152,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::WaistUp,
        framing_label: "Waist-Up 3/4 L",
        framing_prompt: "Waist-up environmental candid shot",
        framing_caption: "waist-up candid shot",
        expected_yaw: "three_quarter_left",
        yaw_prompt: "angled three-quarters left with relaxed posture",
        yaw_caption: "three-quarter left view",
        width: 1024,
        height: 1024,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::FullBody,
        framing_label: "Full-Body 3/4 R",
        framing_prompt: "Full-body head-to-toe environmental photograph",
        framing_caption: "full-body environmental shot",
        expected_yaw: "three_quarter_right",
        yaw_prompt: "standing casually turned three-quarters to the right",
        yaw_caption: "three-quarter right view",
        width: 864,
        height: 1536,
        is_full_body: true,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::Profile,
        framing_label: "Left Profile",
        framing_prompt: "Medium close-up left side-profile portrait",
        framing_caption: "left side profile portrait",
        expected_yaw: "profile_left",
        yaw_prompt: "turned in a clean left side profile looking toward the left edge of frame",
        yaw_caption: "left side profile",
        width: 896,
        height: 1152,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::Expression,
        framing_label: "Candid Front",
        framing_prompt: "Head-and-shoulders candid portrait",
        framing_caption: "head-and-shoulders candid portrait",
        expected_yaw: "front",
        yaw_prompt: "facing forward with natural unposed presence",
        yaw_caption: "front view",
        width: 1024,
        height: 1024,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::FullBody,
        framing_label: "Full-Body Wide",
        framing_prompt: "Full-body horizontal wide environmental photograph",
        framing_caption: "full-body wide horizontal shot",
        expected_yaw: "front",
        yaw_prompt: "facing toward camera in a relaxed standing stance",
        yaw_caption: "front view",
        width: 1440,
        height: 864,
        is_full_body: true,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::Profile,
        framing_label: "Right Profile",
        framing_prompt: "Medium close-up right side-profile portrait",
        framing_caption: "right side profile portrait",
        expected_yaw: "profile_right",
        yaw_prompt: "turned in a clean right side profile looking toward the right edge of frame",
        yaw_caption: "right side profile",
        width: 896,
        height: 1152,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::Lighting,
        framing_label: "Atmospheric 3/4 L",
        framing_prompt: "Medium portrait photographed with natural depth",
        framing_caption: "medium portrait",
        expected_yaw: "three_quarter_left",
        yaw_prompt: "turned three-quarters left toward the key light",
        yaw_caption: "three-quarter left view",
        width: 896,
        height: 1152,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::Action,
        framing_label: "Motion Waist-Up",
        framing_prompt: "Dynamic waist-up candid shot caught mid-movement",
        framing_caption: "candid waist-up mid-motion shot",
        expected_yaw: "three_quarter_right",
        yaw_prompt: "turning three-quarters right toward the camera",
        yaw_caption: "three-quarter right view",
        width: 1152,
        height: 896,
        is_full_body: false,
    },
    ProceduralSlotTemplate {
        category: CharacterShotCategory::FullBody,
        framing_label: "Full-Body Seated",
        framing_prompt: "Full-body wide seated lifestyle photograph",
        framing_caption: "full-body seated shot",
        expected_yaw: "three_quarter_left",
        yaw_prompt: "seated casually angled three-quarters left looking toward camera",
        yaw_caption: "three-quarter left view",
        width: 1280,
        height: 960,
        is_full_body: true,
    },
];

const PROCEDURAL_ENVIRONMENTS: &[(&str, &str)] = &[
    (
        "Botanical",
        "along a sunlit botanical conservatory stone walkway with lush greenery behind",
    ),
    (
        "Bookstore",
        "outside a quiet brick corner bookstore with softly blurred shop windows",
    ),
    (
        "Pier",
        "beside a weathered timber coastal pier overlooking calm harbor water",
    ),
    (
        "Atrium",
        "inside a bright modern glass gallery atrium with minimalist pale walls",
    ),
    (
        "Courtyard",
        "in a historic cobblestone courtyard framed by warm limestone arches",
    ),
    (
        "Autumn Park",
        "along an autumn tree-lined park path scattered with fallen leaves",
    ),
    (
        "Station",
        "on an open-air commuter train platform with soft architectural depth behind",
    ),
    (
        "Bakery",
        "near the timber-framed window of a warm neighborhood bakery",
    ),
    (
        "Bridge",
        "along a stone riverside bridge promenade with distant skyline bokeh",
    ),
    (
        "Terrace",
        "on an elevated hillside stone terrace overlooking rolling hills",
    ),
    (
        "Loft",
        "inside an airy sunlit loft studio with tall industrial windows",
    ),
    (
        "Record Shop",
        "inside a cozy wood-paneled independent vinyl record shop",
    ),
    (
        "Promenade",
        "walking along a breezy seaside stone promenade",
    ),
    (
        "Plaza",
        "in a minimalist concrete museum plaza with clean geometric lines",
    ),
    (
        "Arcade",
        "beneath a covered evening market arcade with soft distant lights",
    ),
    (
        "Trail",
        "along a quiet cedar-lined forest trail with soft mossy foliage behind",
    ),
];

const PROCEDURAL_LIGHTING: &[(&str, &str)] = &[
    (
        "warm late-afternoon side sunlight",
        "warm late-afternoon side light",
    ),
    (
        "crisp directional morning window light",
        "crisp morning window light",
    ),
    (
        "even diffused overcast outdoor daylight",
        "soft overcast daylight",
    ),
    (
        "warm indoor tungsten practical lamp glow",
        "warm tungsten interior light",
    ),
    (
        "cool blue-hour twilight with soft ambient streetlights",
        "cool blue-hour twilight",
    ),
    (
        "dappled afternoon sunlight filtering through tree leaves",
        "dappled afternoon sunlight",
    ),
    ("clean soft open-shade daylight", "soft open-shade daylight"),
    (
        "crisp architectural side sunlight casting clean shadows",
        "crisp directional sunlight",
    ),
    (
        "gentle bounce fill light from pale surrounding stone",
        "soft natural bounce light",
    ),
    (
        "warm golden backlight creating a subtle rim glow",
        "warm golden backlight",
    ),
    (
        "subtle dusk storefront reflections and ambient street glow",
        "ambient dusk street light",
    ),
    (
        "bright wraparound skylight illumination",
        "bright natural skylight",
    ),
];

const PROCEDURAL_EXPRESSIONS: &[(&str, &str)] = &[
    ("with a warm genuine smile", "warm genuine smile"),
    (
        "with a calm thoughtful expression",
        "calm thoughtful expression",
    ),
    (
        "with a subtle confident half-smile",
        "subtle confident half-smile",
    ),
    (
        "caught mid-laugh with naturally crinkled eyes",
        "natural candid laugh",
    ),
    ("with an attentive focused gaze", "attentive focused gaze"),
    (
        "with a serene relaxed neutral expression",
        "serene neutral expression",
    ),
    ("with a slightly curious raised brow", "curious expression"),
    ("with a gentle relaxed smile", "gentle relaxed smile"),
    (
        "with a quiet reflective expression",
        "quiet reflective expression",
    ),
    ("with poised composed calm", "poised composed expression"),
    (
        "with a natural unposed candid expression",
        "natural candid expression",
    ),
    (
        "with a bright approachable smile",
        "bright approachable smile",
    ),
];

const PROCEDURAL_UPPER_OUTFITS: &[&str] = &[
    "wearing a soft charcoal merino knit sweater",
    "wearing a washed sage linen button-down shirt",
    "wearing a structured navy wool peacoat over a light tee",
    "wearing a vintage faded denim jacket over a cream knit",
    "wearing a relaxed oatmeal waffle-knit henley",
    "wearing a tailored espresso corduroy overshirt",
    "wearing a minimalist slate trench coat over a dark mock-neck",
    "wearing a muted olive utility overshirt",
    "wearing a crisp white Oxford shirt with sleeves rolled",
    "wearing a textured heather-taupe cardigan",
    "wearing a matte forest-green quilted jacket",
    "wearing a simple warm-rust cotton crewneck",
    "wearing a tailored houndstooth wool blazer over a white tee",
    "wearing a soft chambray work shirt",
    "wearing a dark plum ribbed turtleneck",
    "wearing a lightweight sand-colored cotton parka",
];

const PROCEDURAL_FULLBODY_OUTFITS: &[&str] = &[
    "wearing a charcoal wool coat, slim dark trousers, and clean white sneakers",
    "wearing a faded denim jacket, oatmeal knit, khaki chinos, and brown loafers",
    "wearing an olive utility jacket, dark straight-leg jeans, and suede desert boots",
    "wearing a navy tailored blazer, white tee, tailored slate trousers, and leather oxfords",
    "wearing a relaxed sand trench coat, charcoal jeans, and grey running shoes",
    "wearing an espresso corduroy overshirt, dark utility pants, and tan trail sneakers",
    "wearing a forest-green knit sweater, relaxed indigo jeans, and canvas low-tops",
    "wearing a matte black cropped jacket, stone twill trousers, and brown leather boots",
    "wearing a camel wool overcoat, dark knit, black trousers, and minimalist sneakers",
    "wearing a heather-grey fleece pullover, dark joggers, and white athletic shoes",
    "wearing a warm-rust cardigan, cream tee, straight raw denim, and suede loafers",
    "wearing a slate windbreaker, charcoal cargo trousers, and grey trail runners",
];

fn generate_procedural_stage2_shot(slot_num: usize) -> CharacterShotSpec {
    // slot_num is 1-indexed (33, 34, ...); offset zero-based into procedural pools with coprime
    // strides so consecutive slots never repeat environments, lighting, expressions, or outfits.
    let k = slot_num.saturating_sub(STAGE2_BLUEPRINTS.len() + 1);
    let tmpl = &PROCEDURAL_SLOT_CYCLE[k % PROCEDURAL_SLOT_CYCLE.len()];
    let (env_short, env_phrase) =
        PROCEDURAL_ENVIRONMENTS[(k * 5 + 3) % PROCEDURAL_ENVIRONMENTS.len()];
    let (light_prompt, light_caption) =
        PROCEDURAL_LIGHTING[(k * 7 + 1) % PROCEDURAL_LIGHTING.len()];
    let (expr_prompt, expr_caption) =
        PROCEDURAL_EXPRESSIONS[(k * 11 + 2) % PROCEDURAL_EXPRESSIONS.len()];
    let outfit_hint = if tmpl.is_full_body {
        PROCEDURAL_FULLBODY_OUTFITS[(k * 5 + 1) % PROCEDURAL_FULLBODY_OUTFITS.len()]
    } else {
        PROCEDURAL_UPPER_OUTFITS[(k * 13 + 4) % PROCEDURAL_UPPER_OUTFITS.len()]
    };
    let lens = if tmpl.is_full_body {
        if tmpl.width > tmpl.height {
            "35mm lens"
        } else {
            "50mm lens"
        }
    } else {
        "85mm lens"
    };

    CharacterShotSpec {
        id: format!("s2-{slot_num:02}"),
        stage: CharacterStage::Stage2Dataset,
        category: tmpl.category,
        label: format!("{env_short} {}", tmpl.framing_label),
        enabled: true,
        prompt_body: format!(
            "{} {} {}, {{outfit}}, {env_phrase}, {light_prompt}, {lens}.",
            tmpl.framing_prompt, tmpl.yaw_prompt, expr_prompt
        ),
        caption_template: format!(
            "{{trigger}}, {}, {}, {expr_caption}, {{outfit}}, {env_phrase}, {light_caption}",
            tmpl.framing_caption, tmpl.yaw_caption
        ),
        outfit_hint: outfit_hint.to_owned(),
        width: tmpl.width,
        height: tmpl.height,
        seed: 200 + slot_num as u64,
        expected_yaw: tmpl.expected_yaw.to_owned(),
        concept_tag_ids: Vec::new(),
    }
}

/// Builds the 2-stage shot matrix (8 canonical Stage 1 anchors + exact `stage2_count` diverse
/// Stage 2 shots clamped to `8..=64`, using curated blueprints for `1..=32` and balanced
/// on-the-fly procedural combinations for `33..=64`).
pub fn build_default_shots_with_count(
    _domain: CharacterDomainPreset,
    stage2_count: usize,
    _keep_signature_outfit: bool,
) -> Vec<CharacterShotSpec> {
    let clamped = stage2_count.clamp(
        MIN_STAGE2_SHOT_COUNT_OVERRIDE,
        MAX_STAGE2_SHOT_COUNT_OVERRIDE,
    );
    let mut shots: Vec<CharacterShotSpec> = STAGE1_ANCHORS.iter().map(blueprint_to_spec).collect();
    let curated = clamped.min(STAGE2_BLUEPRINTS.len());
    shots.extend(
        STAGE2_BLUEPRINTS
            .iter()
            .take(curated)
            .map(blueprint_to_spec),
    );
    for slot_num in (STAGE2_BLUEPRINTS.len() + 1)..=clamped {
        shots.push(generate_procedural_stage2_shot(slot_num));
    }
    shots
}

/// Builds the default 2-stage shot matrix (Stage 1 canonical studio anchors + Stage 2 diverse pack).
pub fn build_default_shots(
    domain: CharacterDomainPreset,
    pack_size: CharacterPackSize,
    keep_signature_outfit: bool,
) -> Vec<CharacterShotSpec> {
    let count = match pack_size {
        CharacterPackSize::Compact12 => 12,
        CharacterPackSize::Standard20 => 20,
        CharacterPackSize::Comprehensive32 => STAGE2_BLUEPRINTS.len(),
        CharacterPackSize::Custom => DEFAULT_CUSTOM_STAGE2_SHOTS as usize,
    };
    build_default_shots_with_count(domain, count, keep_signature_outfit)
}

/// Plans a brand-new, empty structural Stage 2 shot skeleton tailored to `stage2_count` and
/// configured `concept_tags` (zero hardcoded generic prompts/labels/outfits!) for from-scratch
/// Local LLM authoring.
///
/// Guarantees balanced 3D yaw coverage (`front`, `three_quarter_left`, `three_quarter_right`,
/// `profile_left`, `profile_right`) and automatically increases Full-Body + adds dedicated
/// `AccessoryDetail` shots whenever signature concept tags (especially footwear / full-body)
/// are configured, with deterministic tagged vs. untagged contrast assignment.
pub fn plan_tailored_stage2_skeleton(
    stage2_count: usize,
    concept_tags: &[super::character_dataset::CharacterConceptTag],
) -> Vec<CharacterShotSpec> {
    use super::character_dataset::{ConceptCategory, ConceptVisibilityScope};
    use std::collections::BTreeSet;

    let total = stage2_count.clamp(
        MIN_STAGE2_SHOT_COUNT_OVERRIDE,
        MAX_STAGE2_SHOT_COUNT_OVERRIDE,
    );
    let has_fullbody_tag = concept_tags.iter().any(|t| {
        t.scope == ConceptVisibilityScope::FullBody || t.category() == ConceptCategory::Footwear
    });

    // 1. Reserve dedicated `AccessoryDetail` shots for configured concept tags (capped so
    //    core character face/body diversity stays dominant, and always leaving >= 1 main shot).
    let mut detail_slots: Vec<(String, &'static str, u32, u32)> = Vec::new();
    let max_details = (total / 4).clamp(2, 6).min(total.saturating_sub(1));
    for tag in concept_tags {
        if detail_slots.len() >= max_details {
            break;
        }
        let per_tag = if tag.scope == ConceptVisibilityScope::FullBody
            || tag.category() == ConceptCategory::Footwear
        {
            if total >= 16 { 3 } else { 2 }
        } else {
            2
        };
        let detail_yaws = ["front", "three_quarter_left", "three_quarter_right"];
        let detail_dims = [(1024, 1024), (896, 1152), (1024, 1024)];
        for k in 0..per_tag {
            if detail_slots.len() >= max_details {
                break;
            }
            let (w, h) = detail_dims[k % detail_dims.len()];
            detail_slots.push((tag.id.clone(), detail_yaws[k % detail_yaws.len()], w, h));
        }
    }

    let main_count = total.saturating_sub(detail_slots.len());
    // Framing & yaw cycle: when a FullBody/footwear tag is configured, boost Full-Body share (~38%)
    // so both tagged shots and untagged contrast shots have strong multi-angle coverage.
    let cycle: &[(CharacterShotCategory, &'static str, u32, u32)] = if has_fullbody_tag {
        &[
            (CharacterShotCategory::CloseUp, "front", 1024, 1024),
            (
                CharacterShotCategory::FullBody,
                "three_quarter_left",
                864,
                1536,
            ),
            (
                CharacterShotCategory::MediumPortrait,
                "three_quarter_right",
                896,
                1152,
            ),
            (
                CharacterShotCategory::FullBody,
                "three_quarter_right",
                864,
                1536,
            ),
            (CharacterShotCategory::Profile, "profile_left", 896, 1152),
            (CharacterShotCategory::FullBody, "front", 864, 1536),
            (
                CharacterShotCategory::WaistUp,
                "three_quarter_left",
                1024,
                1024,
            ),
            (
                CharacterShotCategory::FullBody,
                "three_quarter_left",
                1280,
                960,
            ),
            (CharacterShotCategory::Expression, "front", 1024, 1024),
            (CharacterShotCategory::Profile, "profile_right", 896, 1152),
            (
                CharacterShotCategory::FullBody,
                "three_quarter_right",
                1440,
                864,
            ),
            (
                CharacterShotCategory::Lighting,
                "three_quarter_right",
                896,
                1152,
            ),
            (
                CharacterShotCategory::Action,
                "three_quarter_left",
                1152,
                896,
            ),
        ]
    } else {
        &[
            (CharacterShotCategory::CloseUp, "front", 1024, 1024),
            (
                CharacterShotCategory::MediumPortrait,
                "three_quarter_right",
                896,
                1152,
            ),
            (
                CharacterShotCategory::Expression,
                "three_quarter_left",
                1024,
                1024,
            ),
            (CharacterShotCategory::Profile, "profile_right", 896, 1152),
            (
                CharacterShotCategory::FullBody,
                "three_quarter_left",
                864,
                1536,
            ),
            (CharacterShotCategory::Lighting, "front", 896, 1152),
            (CharacterShotCategory::WaistUp, "front", 1024, 1024),
            (
                CharacterShotCategory::FullBody,
                "three_quarter_right",
                1280,
                960,
            ),
            (
                CharacterShotCategory::CloseUp,
                "three_quarter_right",
                896,
                1152,
            ),
            (CharacterShotCategory::Profile, "profile_left", 1024, 1024),
            (
                CharacterShotCategory::Action,
                "three_quarter_left",
                1152,
                896,
            ),
            (CharacterShotCategory::FullBody, "front", 864, 1536),
        ]
    };

    let mut shots: Vec<CharacterShotSpec> = Vec::with_capacity(total);
    for idx in 0..main_count {
        let (cat, yaw, w, h) = cycle[idx % cycle.len()];
        let slot_num = idx + 1;
        shots.push(CharacterShotSpec {
            id: format!("s2-{slot_num:02}"),
            stage: CharacterStage::Stage2Dataset,
            category: cat,
            label: format!("Shot {slot_num:02} ({})", cat.short_label()),
            enabled: true,
            prompt_body: String::new(),
            caption_template: String::new(),
            outfit_hint: String::new(),
            width: w,
            height: h,
            seed: 200 + slot_num as u64,
            expected_yaw: yaw.to_owned(),
            concept_tag_ids: Vec::new(),
        });
    }

    for (d_idx, (tag_id, yaw, w, h)) in detail_slots.into_iter().enumerate() {
        let slot_num = main_count + d_idx + 1;
        shots.push(CharacterShotSpec {
            id: format!("s2-{slot_num:02}"),
            stage: CharacterStage::Stage2Dataset,
            category: CharacterShotCategory::AccessoryDetail,
            label: format!("Detail {:02}", d_idx + 1),
            enabled: true,
            prompt_body: String::new(),
            caption_template: String::new(),
            outfit_hint: String::new(),
            width: w,
            height: h,
            seed: 200 + slot_num as u64,
            expected_yaw: yaw.to_owned(),
            concept_tag_ids: vec![tag_id],
        });
    }

    // Distribute configured concept tags evenly across eligible non-detail Stage 2 slots while
    // preserving untagged contrast shots (honoring each tag's `scope` and `target_coverage`).
    for tag in concept_tags {
        let eligible: Vec<usize> = shots
            .iter()
            .enumerate()
            .filter(|(_, s)| tag.scope.matches_shot(s))
            .map(|(i, _)| i)
            .collect();
        let n_elig = eligible.len();
        if n_elig == 0 {
            continue;
        }
        let cov = tag.target_coverage.clamp(0.0, 1.0);
        if cov <= 0.0 {
            continue;
        }
        let want = ((n_elig as f32 * cov).round() as usize).clamp(1, n_elig);
        let mut chosen: BTreeSet<usize> = BTreeSet::new();
        if want == n_elig {
            chosen.extend(eligible.iter().copied());
        } else {
            for k in 0..want {
                let pos = (k * n_elig) / want;
                if let Some(&shot_idx) = eligible.get(pos) {
                    chosen.insert(shot_idx);
                }
            }
            for &shot_idx in &eligible {
                if chosen.len() >= want {
                    break;
                }
                chosen.insert(shot_idx);
            }
        }
        for shot_idx in chosen {
            if let Some(shot) = shots.get_mut(shot_idx)
                && !shot.concept_tag_ids.iter().any(|id| id == &tag.id)
            {
                shot.concept_tag_ids.push(tag.id.clone());
            }
        }
    }

    shots
}

/// Concise human-readable breakdown of the planned Stage 2 shot distribution for confirmation dialogs.
pub fn describe_tailored_stage2_plan(
    stage2_count: usize,
    concept_tags: &[super::character_dataset::CharacterConceptTag],
) -> String {
    let skeleton = plan_tailored_stage2_skeleton(stage2_count, concept_tags);
    let mut close_up = 0usize;
    let mut portrait = 0usize;
    let mut waist_up = 0usize;
    let mut profile = 0usize;
    let mut full_body = 0usize;
    let mut detail = 0usize;
    for s in &skeleton {
        match s.category {
            CharacterShotCategory::CloseUp | CharacterShotCategory::Expression => close_up += 1,
            CharacterShotCategory::MediumPortrait | CharacterShotCategory::Lighting => {
                portrait += 1
            }
            CharacterShotCategory::WaistUp | CharacterShotCategory::Action => waist_up += 1,
            CharacterShotCategory::Profile => profile += 1,
            CharacterShotCategory::FullBody => full_body += 1,
            CharacterShotCategory::AccessoryDetail => detail += 1,
            CharacterShotCategory::Anchor => {}
        }
    }
    let mut parts = vec![
        format!("{close_up} Close-Up"),
        format!("{portrait} Portrait"),
        format!("{profile} Profile"),
        format!("{waist_up} Waist-Up"),
        format!("{full_body} Full-Body"),
    ];
    if detail > 0 {
        parts.push(format!("{detail} Accessory Detail"));
    }
    let mut summary = format!("{} shots: {}", skeleton.len(), parts.join(" · "));
    if !concept_tags.is_empty() {
        let mut tag_parts = Vec::new();
        for tag in concept_tags {
            let tagged = skeleton
                .iter()
                .filter(|s| s.concept_tag_ids.iter().any(|id| id == &tag.id))
                .count();
            let contrast = skeleton
                .iter()
                .filter(|s| {
                    tag.scope.matches_shot(s) && !s.concept_tag_ids.iter().any(|id| id == &tag.id)
                })
                .count();
            tag_parts.push(format!(
                "`{}` ({tagged} tagged, {contrast} contrast)",
                tag.display_name()
            ));
        }
        summary.push_str(&format!("\nConcept coverage: {}", tag_parts.join("; ")));
    }
    summary
}
