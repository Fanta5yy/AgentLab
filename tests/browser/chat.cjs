const { chromium } = require("playwright");
const assert = require("node:assert/strict");

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH });
  try {
    const [, , dev, prod] = process.argv;
    const page = await browser.newPage();
    const errors = [];
    page.on("console", message => { if (message.type() === "error") errors.push(message.text()); });
    page.on("request", req => {
      const url = new URL(req.url());
      if (/^https?:/.test(url.protocol) && url.hostname !== "127.0.0.1") errors.push("external request");
    });
    page.on("pageerror", e => errors.push(e.message));
    page.setDefaultTimeout(6500);
    const button = name => page.getByRole("button", {name, exact:true});
    const wait = text => page.getByText(text, {exact:true}).last().waitFor().catch(async e => { console.error(await page.locator("body").innerText(), errors); throw e; });
    const input = page.locator("textarea");
    async function send(text) {
      await input.fill(text);
      await button("发送消息").click();
    }
    await page.goto(dev);
    await wait("有什么想一起完成的？");
    assert.equal(await page.getByText("示例会话").count(), 0);
    await send("第一轮");
    await wait("中文实时");
    await wait("中文实时回复已完成");
    await page.locator('[data-look="message-bot"]').hover();
    await button("引用回复").last().click();
    await wait("AgentLab · 中文实时回复已完成");
    await send("等待停止");
    await wait("正在等待下一步操作");
    await page.reload();
    await wait("正在等待下一步操作");
    assert.equal(await page.locator("blockquote").count(), 1);
    await input.fill("保留草稿");
    await input.press("Enter");
    await button("停止执行").click();
    await wait("已停止本轮执行。");
    assert.equal(await input.inputValue(), "保留草稿");
    await send("批准写入");
    await wait("./.agentlab/settings.json");
    await page.reload();
    await button("允许一次").click();
    await wait("已允许");
    await wait("工具调用结束");
    await page.setViewportSize({width:390, height:820});
    await page.goto(prod);
    await wait("工具调用结束");
    assert.equal(await button("允许一次").count(), 0);
    await send("生产回归");
    await page.locator('[data-look="message-bot"]').nth(2).getByText("中文实时回复已完成").waitFor();
    await page.reload();
    await wait("生产回归");
    assert.equal(await page.locator('[data-look="message-user"]').count(), 4);
    assert.equal(await page.locator('[data-look="message-bot"]').count(), 3);
    const requests = [];
    page.on("request", req => { if (new URL(req.url()).pathname.startsWith("/api/")) requests.push(req.url()); });
    await page.goto(dev + "/preview.html");
    await wait("示例会话");
    await input.fill("本地样例");
    await input.press("Enter");
    await wait("本地样例");
    assert.deepEqual(requests, []);
    assert.deepEqual(errors, []);
    console.log("OK: streaming, quote, reload, stop, approval, mobile production, preview isolation");
  } finally {
    await browser.close();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
