/* Run after build.py with Node and playwright-core installed. */
const { chromium } = require("playwright-core");
const fs = require("node:fs");
const { pathToFileURL } = require("node:url");
const assert = require("node:assert/strict");

async function verify() {
  const browser = await chromium.launch({
    channel: "chrome",
    args: ["--disable-dev-shm-usage"],
  });
  try {
    const page = await browser.newPage({
      viewport: { width: 1280, height: 900 },
      offline: true,
    });
    const errors = [];
    page.on("pageerror", (e) => errors.push(e.message));
    await page.goto(pathToFileURL("index.html").href);
    await page.waitForSelector("#result", { timeout: 12000 });
    for (const [i, key] of ["iris", "housing", "churn", "sentiment"].entries()) {
      await page.locator("nav button").nth(i).click();
      const data = JSON.parse(
        fs.readFileSync("Datasets/" + key + "-check.json"),
      );
      const expectedCount = {iris: 30, housing: 4128, churn: 1409, sentiment: 390}[key];
      assert.equal(data[0].length, expectedCount);
      assert.equal(data[1].length, expectedCount);
      const error = await page.evaluate(
        ([key, [rows, refs]]) =>
          Math.max(
            ...rows.map((row, i) => {
              const result = predict(key, row);
              return Array.isArray(result)
                ? Math.max(...result.map((x, j) => Math.abs(x - refs[i][j])))
                : Math.abs(result - refs[i]);
            }),
          ),
        [key, data],
      );
      console.log(
        key,
        data[0].length,
        "predictions, maximum absolute error",
        error,
      );
      assert(error < (key === "housing" ? 0.01 : 1e-8));
      const result = page.locator("#result");
      const before = await result.innerText();
      await page.selectOption("#preset", { index: 1 });
      assert.notEqual(await result.innerText(), before);
      await page.selectOption("#preset", { index: 0 });
      if (key === "sentiment") {
        assert.match(before, /Positive/);
        await page.fill("#review", "Terrible movie, a waste of time.");
        assert.match(await result.innerText(), /Negative/);
        assert(await page.locator(".factor").count() > 0);
        await page.fill("#review", "the 123!");
        assert.equal(await result.innerText(), "Add more detail");
        assert.equal(await page.locator(".factor").count(), 0);
        await page.fill("#review", "I didn’t like this movie.");
        assert.match(await result.innerText(), /Negative/);
      } else {
        await page.locator("#controls input").first().press("End");
      }
      assert.notEqual(await result.innerText(), before);
      await page.click("#reset");
      assert.equal(await result.innerText(), before);
      if (key === "housing") {
        await page.locator("#total_rooms").press("Home");
        assert.equal(await result.innerText(), "Check totals");
        assert.equal(await page.locator("#plot svg").count(), 0);
        await page.click("#reset");
        await page.click("#more summary");
        await page.locator("#population").press("Home");
        assert.match(await page.locator("#why").innerText(), /Population/);
        await page.click("#reset");
        assert.equal(await result.innerText(), before);
        assert.equal(await page.locator("#plot svg").count(), 1);
      }
      if (key === "sentiment") {
        await page.selectOption("#preset", {label:"Write your own"});
        assert.equal(await result.innerText(), "Add more detail");
        await page.fill("#review", "great ".repeat(400));
        assert.equal((await page.locator("#review").inputValue()).length, 2000);
        assert.match(await result.innerText(), /Positive/);
        await page.click("#reset");
        assert.equal(await page.locator("#review").inputValue(), "");
      }
      await page.setViewportSize({ width: 375, height: 800 });
      assert(
        await page.evaluate(() => document.documentElement.scrollWidth <= 375),
      );
      await page.setViewportSize({ width: 1280, height: 900 });
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
}
verify().catch((e) => {
  console.error(e);
  process.exitCode = 1;
});
