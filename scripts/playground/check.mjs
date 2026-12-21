/** Exercise the deployed Python worker and rendered charts in Chrome. */
import assert from "node:assert/strict";
import {chromium} from "playwright-core";

const browser = await chromium.launch({channel: "chrome"});
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", error => errors.push(error.message));
  const pad = page.locator("python-scratchpad").first();
  const select = pad.locator("select");
  const code = pad.locator(".cm-content");
  const alert = pad.locator("[role=alert]");
  const plot = pad.locator("time-plot");
  const status = pad.locator("[role=status]");
  async function result() {
    await pad.locator('[data-outcome="ok"],[data-outcome="issues"]').waitFor({timeout: 150000});
    if (await alert.isVisible()) throw new Error(await alert.innerText());
    assert.match(await status.innerText(), /Run complete/);
  }
  async function replace(text) {
    await code.press("Control+a");
    await page.keyboard.insertText(text);
  }
  await page.goto(process.argv[2], {waitUntil: "domcontentloaded"});
  await result();
  const original = await code.innerText();
  const examples = await select.locator("option").allTextContents();
  assert.ok(examples.length >= 2);
  assert.ok(await code.locator(".tok-keyword").count());
  assert.ok(await pad.locator(".sp-lab a").count() >= 3);
  assert.ok(await pad.locator("[data-live]").isChecked());
  const screen = pad.locator("[data-screen]");
  await screen.click();
  await pad.locator("[data-screen][aria-pressed=true]").waitFor();
  let charts = 0;
  for (const name of examples) {
    await select.selectOption({label: name});
    await result();
    if (await plot.count()) {
      charts++;
      const chart = plot.first();
      await chart.locator(":scope > svg").waitFor();
      await chart.getByRole("button", {name: "Zoom in"}).click();
      await chart.getByRole("button", {name: "Reset", exact: false}).click();
      await chart.locator(":scope > svg").hover();
      assert.ok(await chart.locator("output").innerText());
    }
    if (name === "Midazolam doses") {
      await pad.locator("[data-tab=messages]").click();
      assert.match(await pad.locator("[data-panel=messages]").innerText(), /112\.37[0-9]+ nanomolar/);
      await pad.locator("[data-tab=plot]").click();
    }
    if (name === "PEtab fit") {
      const messages = await pad.locator("[data-panel=messages]").innerText();
      assert.match(messages, /Nominal log likelihood: -432\.038550/);
      assert.match(messages, /After 2 iterations: -232\.655134/);
    }
    console.log("Ran", name);
  }
  assert.ok(charts);
  await screen.click();
  await select.selectOption({label: examples[0]});
  await result();
  await replace(original + '\nprint("live edit")');
  await result();
  await pad.locator("[data-tab=messages]").click();
  assert.match(await pad.locator("[data-panel=messages]").innerText(), /live edit/);
  await replace('raise ValueError("Check <script>")');
  await alert.waitFor();
  assert.match(await alert.innerText(), /ValueError/);
  assert.match(await alert.innerText(), /raise ValueError/);
  assert.equal(await alert.locator("script").count(), 0);
  await pad.locator("[data-reset]").click();
  await result();
  await pad.locator("[data-live]").uncheck();
  await replace('print("manual")');
  assert.match(await status.innerText(), /Live paused/);
  await code.press("Control+Enter");
  await result();
  assert.match(await pad.locator("[data-panel=messages]").innerText(), /manual/);
  await pad.locator("input[type=file]").setInputFiles({
    name: "transfer.xml",
    mimeType: "application/xml",
    buffer: Buffer.from(`<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
      <model id="transfer"><listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>
      <listOfSpecies><species id="stock" compartment="cell" initialAmount="4" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/></listOfSpecies>
      <listOfRules><rateRule variable="stock"><math xmlns="http://www.w3.org/1998/Math/MathML"><cn>1</cn></math></rateRule></listOfRules>
      </model></sbml>`),
  });
  await select.locator("option[value=upload]").waitFor({state:"attached"});
  await result();
  await pad.locator("[data-tab=table]").click();
  const rows = pad.locator("[data-panel=table] tbody tr");
  assert.equal(await rows.count(), 201);
  assert.equal(await rows.first().locator("td").first().innerText(), "stock");
  const final = Number(await rows.last().locator("td").last().innerText());
  assert.ok(Math.abs(final - 104) < 1e-6);
  await pad.locator("[data-tab=sbml]").click();
  assert.match(await pad.locator("[data-panel=sbml]").innerText(), /id="transfer"/);
  assert.deepEqual(errors, []);
  console.log("Verified live edits, interactive plots, full screen, tracebacks, manual runs and SBML upload.");
} finally {
  await browser.close();
}
