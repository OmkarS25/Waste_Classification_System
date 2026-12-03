export type Bin = "Recycling" | "Compost" | "Landfill" | "Special collection";

export type WasteStream = {
  label: string;
  slug: string;
  short: string;
  icon:
    | "package"
    | "apple"
    | "glass"
    | "wrench"
    | "trash"
    | "file"
    | "cup"
    | "shirt"
    | "leaf";
  color: string;
  tint: string;
  description: string;
  examples: string[];
  bin: Bin;
  prep: string[];
  tip: string;
  count: number;
  sample: string;
  gallery: string[];
  metrics: {
    precision: number;
    recall: number;
    f1: number;
    support: number;
  };
};

export const WASTE_STREAMS: WasteStream[] = [
  {
    label: "Cardboard",
    slug: "cardboard",
    short: "Boxes, cartons, packaging",
    icon: "package",
    color: "#d97706",
    tint: "bg-amber-500/10 text-amber-600 dark:text-amber-400",
    description:
      "Corrugated board and paperboard packaging. Flatten it so collection trucks can carry more material per trip.",
    examples: ["Shipping boxes", "Cereal cartons", "Egg cartons", "Paper tubes"],
    bin: "Recycling",
    prep: ["Remove tape and labels", "Flatten boxes", "Keep dry and clean"],
    tip: "A flattened box takes up roughly a fifth of the space of an assembled one.",
    count: 461,
    sample: "/samples/cardboard-1.jpg",
    gallery: ["/samples/cardboard-1.jpg", "/samples/cardboard-2.jpg", "/samples/cardboard-3.jpg"],
    metrics: { precision: 0.75, recall: 0.87, f1: 0.81, support: 46 },
  },
  {
    label: "Food Organics",
    slug: "food-organics",
    short: "Scraps, peels, leftovers",
    icon: "apple",
    color: "#84cc16",
    tint: "bg-lime-500/10 text-lime-600 dark:text-lime-400",
    description:
      "Putrescible kitchen waste that belongs in compost or organics collection, not landfill.",
    examples: ["Fruit peels", "Coffee grounds", "Plate scrapings", "Garden cuttings"],
    bin: "Compost",
    prep: ["Drain excess liquid", "Remove packaging", "Use a lined or sealed bin"],
    tip: "Composting food scraps keeps methane-producing material out of landfill.",
    count: 411,
    sample: "/samples/food_organics-1.jpg",
    gallery: [
      "/samples/food_organics-1.jpg",
      "/samples/food_organics-2.jpg",
      "/samples/food_organics-3.jpg",
    ],
    metrics: { precision: 0.88, recall: 0.68, f1: 0.77, support: 41 },
  },
  {
    label: "Glass",
    slug: "glass",
    short: "Bottles, jars, containers",
    icon: "glass",
    color: "#0ea5e9",
    tint: "bg-sky-500/10 text-sky-600 dark:text-sky-400",
    description:
      "Container glass can be recycled endlessly without loss of quality. Rinse it and keep lids separate.",
    examples: ["Beverage bottles", "Sauce jars", "Cosmetic jars", "Food containers"],
    bin: "Recycling",
    prep: ["Empty and rinse", "Remove lids and caps", "Do not bag"],
    tip: "Recycled glass melts at a lower temperature than raw materials, saving energy.",
    count: 420,
    sample: "/samples/glass-1.jpg",
    gallery: ["/samples/glass-1.jpg", "/samples/glass-2.jpg", "/samples/glass-3.jpg"],
    metrics: { precision: 0.75, recall: 0.95, f1: 0.84, support: 42 },
  },
  {
    label: "Metal",
    slug: "metal",
    short: "Cans, tins, foil",
    icon: "wrench",
    color: "#64748b",
    tint: "bg-slate-500/10 text-slate-600 dark:text-slate-300",
    description:
      "Aluminium and steel containers are high-value recyclables. Empty them and leave the lid inside the can.",
    examples: ["Drink cans", "Food tins", "Aerosol cans", "Clean foil"],
    bin: "Recycling",
    prep: ["Empty and rinse", "Push lids inside cans", "Scrunch foil into a ball"],
    tip: "Recycling one aluminium can saves enough energy to run a TV for about three hours.",
    count: 790,
    sample: "/samples/metal-1.jpg",
    gallery: ["/samples/metal-1.jpg", "/samples/metal-2.jpg", "/samples/metal-3.jpg"],
    metrics: { precision: 0.85, recall: 0.86, f1: 0.86, support: 79 },
  },
  {
    label: "Miscellaneous Trash",
    slug: "miscellaneous-trash",
    short: "Mixed, non-recyclable items",
    icon: "trash",
    color: "#71717a",
    tint: "bg-zinc-500/10 text-zinc-600 dark:text-zinc-300",
    description:
      "The catch-all stream for items that do not fit a clean material category. When in doubt, check locally.",
    examples: ["Used tissues", "Broken ceramics", "Rubber scraps", "Mixed packaging"],
    bin: "Landfill",
    prep: ["Bag small or messy items", "Keep hazardous waste out", "Check local rules"],
    tip: "Contamination is the biggest reason whole recycling loads get rejected.",
    count: 495,
    sample: "/samples/misc-1.jpg",
    gallery: ["/samples/misc-1.jpg", "/samples/misc-2.jpg", "/samples/misc-3.jpg"],
    metrics: { precision: 0.67, recall: 0.74, f1: 0.7, support: 50 },
  },
  {
    label: "Paper",
    slug: "paper",
    short: "Sheets, newsprint, mail",
    icon: "file",
    color: "#3b82f6",
    tint: "bg-blue-500/10 text-blue-600 dark:text-blue-400",
    description:
      "Clean office paper, newspaper and mail. Soiled or waxy paper belongs with general waste.",
    examples: ["Newspapers", "Magazines", "Office paper", "Envelopes"],
    bin: "Recycling",
    prep: ["Keep dry", "Remove plastic wrap", "Do not shred unless accepted"],
    tip: "Recycling one tonne of paper can save around 17 trees and thousands of litres of water.",
    count: 500,
    sample: "/samples/paper-1.jpg",
    gallery: ["/samples/paper-1.jpg", "/samples/paper-2.jpg", "/samples/paper-3.jpg"],
    metrics: { precision: 0.88, recall: 0.84, f1: 0.86, support: 50 },
  },
  {
    label: "Plastic",
    slug: "plastic",
    short: "Bottles, containers, film",
    icon: "cup",
    color: "#14b8a6",
    tint: "bg-teal-500/10 text-teal-600 dark:text-teal-400",
    description:
      "Rigid plastic containers are the easiest to recover. Film and multi-layer packaging usually are not.",
    examples: ["Drink bottles", "Detergent bottles", "Tubs and trays", "Caps"],
    bin: "Recycling",
    prep: ["Empty and rinse", "Keep caps on where accepted", "Check the resin code"],
    tip: "A plastic bottle can take centuries to break down in landfill. Recycling keeps it in circulation.",
    count: 921,
    sample: "/samples/plastic-1.jpg",
    gallery: ["/samples/plastic-1.jpg", "/samples/plastic-2.jpg", "/samples/plastic-3.jpg"],
    metrics: { precision: 0.93, recall: 0.67, f1: 0.78, support: 92 },
  },
  {
    label: "Textile Trash",
    slug: "textile-trash",
    short: "Clothing, fabric, shoes",
    icon: "shirt",
    color: "#8b5cf6",
    tint: "bg-violet-500/10 text-violet-600 dark:text-violet-400",
    description:
      "Wearable clothing should be donated first. Worn-out fabric belongs in textile recovery, not the bin.",
    examples: ["Old clothes", "Shoes", "Bed linen", "Fabric offcuts"],
    bin: "Special collection",
    prep: ["Wash and dry", "Bag pairs of shoes together", "Keep out of mixed recycling"],
    tip: "Textiles are one of the fastest-growing waste streams in many cities.",
    count: 318,
    sample: "/samples/textile-1.jpg",
    gallery: ["/samples/textile-1.jpg", "/samples/textile-2.jpg", "/samples/textile-3.jpg"],
    metrics: { precision: 0.77, recall: 0.94, f1: 0.85, support: 32 },
  },
  {
    label: "Vegetation",
    slug: "vegetation",
    short: "Leaves, branches, garden waste",
    icon: "leaf",
    color: "#10b981",
    tint: "bg-emerald-500/10 text-emerald-600 dark:text-emerald-400",
    description:
      "Garden and green waste that can be composted or mulched. Keep plastics and ties out of the pile.",
    examples: ["Leaves", "Twigs", "Grass clippings", "Plant trimmings"],
    bin: "Compost",
    prep: ["Remove bags, ties and pots", "Cut long branches", "Keep out of landfill bins"],
    tip: "Mulching leaves in place returns nutrients to the soil and saves collection trips.",
    count: 436,
    sample: "/samples/vegetation-1.jpg",
    gallery: ["/samples/vegetation-1.jpg", "/samples/vegetation-2.jpg", "/samples/vegetation-3.jpg"],
    metrics: { precision: 0.86, recall: 0.95, f1: 0.9, support: 44 },
  },
];

export const STREAM_BY_LABEL = Object.fromEntries(
  WASTE_STREAMS.map((stream) => [stream.label, stream]),
) as Record<string, WasteStream>;

export const BIN_TONES: Record<Bin, string> = {
  Recycling:
    "border-emerald-500/25 bg-emerald-500/10 text-emerald-700 dark:text-emerald-300",
  Compost:
    "border-lime-500/25 bg-lime-500/10 text-lime-700 dark:text-lime-300",
  Landfill:
    "border-zinc-500/25 bg-zinc-500/10 text-zinc-700 dark:text-zinc-300",
  "Special collection":
    "border-amber-500/25 bg-amber-500/10 text-amber-700 dark:text-amber-300",
};

export const QUICK_PICKS = [
  { src: "/samples/metal-1.jpg", label: "Metal can", expected: "Metal" },
  { src: "/samples/water_bottle.jpg", label: "Water bottle", expected: "Plastic" },
  { src: "/samples/glass-2.jpg", label: "Glass jar", expected: "Glass" },
  { src: "/samples/paper-1.jpg", label: "Paper waste", expected: "Paper" },
  { src: "/samples/cardboard-1.jpg", label: "Cardboard box", expected: "Cardboard" },
  { src: "/samples/food_organics-1.jpg", label: "Food scraps", expected: "Food Organics" },
];

export const DATASET = {
  name: "RealWaste",
  source: "https://github.com/OmkarS25/realwaste",
  description:
    "Images collected inside an authentic landfill environment, spanning nine major material types.",
  totalImages: 4752,
  classes: 9,
  split: { train: 3800, validation: 476, test: 476 },
  imbalance:
    "Plastic and Metal are roughly three times larger than Textile Trash, so the training run used class weights and stratified splits.",
};

export const MODEL = {
  name: "InceptionV3 transfer-learning classifier",
  framework: "Keras 3 · Torch backend",
  input: "299 × 299 × 3",
  parameters: 22329641,
  sizeMb: 89.7,
  backbone: "InceptionV3, ImageNet weights",
  fineTuning: "Last 5 backbone layers unfrozen",
  head: "GAP → Dense(256, ReLU) → Dropout(0.5) → Dense(9, softmax)",
  training: "Adam · categorical cross-entropy · 50 epochs · early stopping · class weights",
  augmentation: "90° rotation · 45° shear · horizontal flip · rescale 1/255",
};

export const METRICS = {
  test: {
    accuracy: 0.82,
    macroF1: 0.82,
    weightedF1: 0.82,
    support: 476,
  },
  train: { accuracy: 0.87, macroF1: 0.88, support: 3800 },
};

export const PIPELINE = [
  {
    title: "Curate the dataset",
    description:
      "4,752 RealWaste images across nine classes, stratified into an 80/10/10 train–validation–test split.",
    detail: "random_state=42 · 3,800 train · 476 validation · 476 test",
  },
  {
    title: "Augment the training set",
    description:
      "Rotation, shear and horizontal flips teach the model that a bottle is still a bottle upside down.",
    detail: "90° rotation · 45° shear · horizontal flip · rescale",
  },
  {
    title: "Transfer the backbone",
    description:
      "InceptionV3 arrives with ImageNet features. The last five layers are unfrozen to adapt to waste textures.",
    detail: "20.3M frozen parameters · last 5 layers trainable",
  },
  {
    title: "Attach a compact head",
    description:
      "Global average pooling keeps the classifier small while a 50% dropout layer fights overfitting.",
    detail: "GAP → Dense 256 → Dropout 0.5 → Dense 9",
  },
  {
    title: "Train with guardrails",
    description:
      "Adam, categorical cross-entropy, early stopping and class weights compensate for the imbalanced classes.",
    detail: "50 epochs · early stopping · class weights",
  },
  {
    title: "Evaluate and ship",
    description:
      "The held-out test set settles at 82% accuracy and a 0.82 macro F1 score across all nine streams.",
    detail: "82% test accuracy · 0.82 macro F1 · 476 test images",
  },
];

export const FAQS = [
  {
    question: "How accurate is the classifier?",
    answer:
      "On the held-out 476-image test split the model reaches 82% accuracy with a 0.82 macro F1 score. Per-class F1 ranges from 0.70 for Miscellaneous Trash to 0.90 for Vegetation. Accuracy is a summary, not a guarantee: lighting, occlusion and unusual packaging still cause mistakes.",
  },
  {
    question: "What happens to the images I upload?",
    answer:
      "Images are decoded in memory by the FastAPI service, resized to 299×299 and passed through the model. They are not persisted. Only the optional thumbs-up / thumbs-down feedback is written to a local JSONL log if you choose to submit it.",
  },
  {
    question: "Does it work on real landfill photos?",
    answer:
      "The training data comes from a working landfill, so the model has seen dirty, overlapping and partially occluded objects. That also means it is sensitive to the same conditions: a clean studio photo of a bottle and a crushed bottle in a mixed pile are different problems.",
  },
  {
    question: "Why does the website use Base UI?",
    answer:
      "shadcn/ui now supports multiple behaviour engines. This project uses the Base UI flavour, so every dialog, menu, tooltip and tab is source-owned, accessible and styled with the same Tailwind tokens rather than locked behind a runtime component library.",
  },
  {
    question: "Can I run everything locally?",
    answer:
      "Yes. Start the FastAPI service with uvicorn, then run the Next.js app with npm run dev. Keras 3 runs the model on the PyTorch backend, so a full TensorFlow install is not required for inference.",
  },
  {
    question: "How should I read the confidence score?",
    answer:
      "A softmax score is the model's relative preference among the nine trained classes, not a calibrated probability that the prediction is correct. Use it to compare alternatives, not as a safety threshold for automated sorting.",
  },
];

export const TIPS = [
  {
    title: "Rinse before you recycle",
    body: "A quick rinse removes food residue that contaminates paper and lowers the value of plastics.",
  },
  {
    title: "Keep the lid with the bottle",
    body: "Modern recycling lines can handle caps. Loose caps fall through screens and end up as litter.",
  },
  {
    title: "Flatten, don't crush",
    body: "Flatten boxes to save space, but avoid crushing cans so tightly that sorting equipment cannot read them.",
  },
  {
    title: "When in doubt, find out",
    body: "Local rules differ. A 30-second check with your municipality beats a contaminated recycling load.",
  },
];

export const NAV_LINKS = [
  { href: "/", label: "Overview" },
  { href: "/classify", label: "Classify" },
  { href: "/insights", label: "Insights" },
  { href: "/model", label: "Model" },
  { href: "/guide", label: "Disposal guide" },
];

export const GITHUB_URL = "https://github.com/OmkarS25/realwaste";

export function pct(value: number, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`;
}

export function formatCount(value: number) {
  return new Intl.NumberFormat("en-US").format(value);
}
