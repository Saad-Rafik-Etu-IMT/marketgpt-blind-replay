import { expect, test } from "@playwright/test";

test("an imported development snapshot appears in both inventory and training", async ({ page }) => {
  await page.goto("/");
  const navigation = page.getByRole("navigation", { name: "Laboratories" });
  await navigation.getByRole("link", { name: "Data", exact: true }).click();
  await page.getByText("Import a development CSV", { exact: true }).click();
  await page.getByLabel("Asset symbol").fill("FIXTURE");
  await page.getByLabel("Data origin").fill("Browser test generated daily bars");
  const rows = Array.from({ length: 90 }, (_, i) => {
    const day = new Date(Date.UTC(2010, 0, 1 + i)).toISOString().slice(0, 10);
    return [day, 10, 11, 9, 10, 2000, 10].join(",");
  });
  await page.getByLabel("CSV file").setInputFiles({
    name: "fixture.csv", mimeType: "text/csv",
    buffer: Buffer.from(["date,open,high,low,close,volume,adjusted_close", ...rows].join("\n")),
  });
  await page.getByRole("button", { name: "Import source" }).click();
  await expect(page.getByText("Imported 90 rows. Dropped 0 incomplete rows.")).toBeVisible();
  await expect(page.getByRole("row").filter({ hasText: /FIXTURE_/ })).toContainText("verified");
  await navigation.getByRole("link", { name: "Training", exact: true }).click();
  await page.getByRole("button", { name: "Continue", exact: true }).click();
  const source = page.getByRole("checkbox", { name: /fixture/i });
  await source.check();
  await expect(source).toBeChecked();
});
