const path = require("path");
const { chromium } = require("playwright");

const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "assets", "screenshots");
const URL = process.env.SEMANTISCOPE_URL || "http://127.0.0.1:8501";

async function capture(page, tabName, fileName) {
  if (tabName) {
    const tab = page.getByRole("tab", { name: tabName, exact: true });
    const count = await tab.count();
    if (count !== 1) {
      throw new Error(`Expected exactly one tab named ${tabName}, found ${count}`);
    }
    await tab.click();
  }
  await page.waitForTimeout(1200);
  await page.screenshot({ path: path.join(OUT, fileName), fullPage: true });
}

(async () => {
  const browser = await chromium.launch({ headless: true });
  const page = await browser.newPage({ viewport: { width: 1440, height: 1100 }, deviceScaleFactor: 1 });
  await page.goto(URL, { waitUntil: "domcontentloaded", timeout: 30000 });
  await page.getByText("SemantiScope: Semantic Representation", { exact: false }).waitFor({ timeout: 30000 });

  await capture(page, "TF-IDF and LSA", "01-tfidf-lsa.png");
  await capture(page, "Word2Vec", "02-word2vec.png");
  await capture(page, "GloVe Analogies", "03-glove-analogy.png");
  await capture(page, "FastText and Sent2Vec", "04-fasttext-sent2vec.png");

  await browser.close();
})();
