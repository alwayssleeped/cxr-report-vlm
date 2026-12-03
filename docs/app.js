const repository = "https://github.com/alwayssleeped/cxr-report-vlm";

const modules = {
  ark: ["冻结视觉主干", "Ark⁺ 视觉编码器", "使用 Ark⁺ 的 Swin-Large 视觉主干编码胸片，在 Stage-3 取得 48×48 的特征网格。每个位置用一个 768 维向量表示，展平得到 2,304 个视觉 token。", "[B, 3, 768, 768] → [B, 2304, 768]", "视觉语言对齐阶段冻结视觉主干，更新后续桥接模块。"],
  adapter: ["可训练桥接", "RegionAdapter 与位置编码", "残差 MLP 对各位置的视觉特征做适配，随后加入二维网格的位置信息。输出仍保持 2,304 个 token，为 Perceiver 提供带位置的特征。", "[B, 2304, 768] → [B, 2304, 768]", "RegionAdapter 与位置编码之后的特征可用于病灶探针。RegionAdapter 本身的独立贡献仍需要单独对照。"],
  perceiver: ["可训练桥接", "Perceiver 视觉压缩", "64 个可学习 Query 通过两层交叉注意力读取密集特征，密集特征提供 Key 和 Value。每个 Query 汇总出一个输出向量，将视觉前缀的 token 数缩小至 64。", "[B, 2304, 768] → [B, 64, 768]", "配对探针中，压缩后宏平均 AUROC 从 0.8437 提升至 0.8586。结论限定于已评估的区域病灶标签。"],
  projector: ["可训练桥接", "Projector 维度映射", "单层线性投影将 768 维视觉向量映射为 Qwen 的 3,584 维输入。64 个投影向量会作为视觉前缀拼接到文本向量前。", "[B, 64, 768] → [B, 64, 3584]", "另一组配对探针中，投影前后 AUROC 为 0.8609 和 0.8564，差值的 95% 置信区间跨零。"],
  qwen: ["冻结主干，后续可训练 LoRA", "Qwen2.5-7B 报告生成", "报告损失通过冻结的 Qwen 反传到桥接层。后续指令微调阶段更新桥接与 LoRA。推理时逐个生成文本 token，直到 EOS 或到达长度上限。", "64 个视觉前缀 + 文本上下文 → 报告", "旧 M0 的 Selector 对照使用视觉前缀输入。两阶段 LoRA 基线同时使用报告指令。"],
};

const resultViews = {
  baseline: `<div class="metric-row"><div><strong>2,461</strong><span>正位胸片记录</span></div><div><strong>0.4347</strong><span>14 类标签 Micro-F1</span></div><div><strong>0</strong><span>空输出与长度触顶记录</span></div></div><h3>两阶段 LoRA 基线</h3><p>按照 LLaVA-Rad 的报告评测口径，评估经过视觉对齐和指令微调的 Ark⁺–Qwen 模型。0.4347 是 Bootstrap 汇总的中位数。生成时采用贪心解码和 256 token 上限。</p>`,
  probes: `<div class="metric-row"><div><strong>1,889</strong><span>胸片，来自 485 名患者</span></div><div><strong>51</strong><span>达到统计条件的区域病灶组合</span></div><div><strong>≈0.86</strong><span>压缩后和投影后宏平均 AUROC</span></div></div><h3>视觉特征中仍有可读的病灶信号</h3><p>在两组分别训练的配对探针实验中，压缩前后 AUROC 为 0.8437 与 0.8586，投影前后为 0.8609 与 0.8564。投影差值 95% CI 为 [−0.0157, +0.0060]。这些结果支持所测病灶标签可读，完整报告的表达需要单独验证。</p>`,
  selector: `<div class="table-scroll"><table><thead><tr><th>队列</th><th>规模</th><th>基线 Micro-F1</th><th>Selector Micro-F1</th></tr></thead><tbody><tr><td>MIMIC 开发集</td><td>1,663 条，485 名患者</td><td>0.3662</td><td>0.3887</td></tr><tr><td>OpenI 外部集</td><td>3,826 名患者</td><td>0.1556</td><td>0.1501</td></tr></tbody></table></div><h3>开发集收益在外部主指标上未复现</h3><p>两组同初始化、同预算各训练 313 步。开发集患者级配对差值 95% CI 为 [+0.0087, +0.0360]，OpenI 为 [−0.0181, +0.0069]。历史 OpenI 生成中，两组正常结束分别为 0/3,826 和 1/3,826，后续重点排查重复和截断。</p>`,
};

const grid = document.querySelector(".grid-representation");
for (let index = 0; index < 128; index += 1) grid.append(document.createElement("i"));

function bindTabs(selector, render) {
  const buttons = [...document.querySelectorAll(selector)];
  function select(button) {
    buttons.forEach((item) => {
      item.setAttribute("aria-selected", String(item === button));
      item.tabIndex = item === button ? 0 : -1;
    });
    render(button);
  }
  buttons.forEach((button, index) => {
    button.addEventListener("click", () => select(button));
    button.addEventListener("keydown", (event) => {
      let next;
      if (["ArrowRight", "ArrowDown"].includes(event.key)) next = (index + 1) % buttons.length;
      if (["ArrowLeft", "ArrowUp"].includes(event.key)) next = (index + buttons.length - 1) % buttons.length;
      if (event.key === "Home") next = 0;
      if (event.key === "End") next = buttons.length - 1;
      if (next === undefined) return;
      event.preventDefault();
      select(buttons[next]);
      buttons[next].focus();
    });
  });
}

bindTabs("[data-module]", (button) => {
  const values = modules[button.dataset.module];
  ["module-tag", "module-title", "module-body", "module-shape", "module-note"].forEach((id, index) => {
    document.getElementById(id).textContent = values[index];
  });
  document.getElementById("module-description").setAttribute("aria-labelledby", button.id);
});

bindTabs("[data-result]", (button) => {
  const panel = document.getElementById("result-panel");
  panel.innerHTML = resultViews[button.dataset.result];
  panel.setAttribute("aria-labelledby", button.id);
});

const sourceLink = document.getElementById("repository-link");
sourceLink.href = repository;
sourceLink.textContent = "查看 GitHub 代码与运行说明";

document.getElementById("copy-command").addEventListener("click", async () => {
  const command = document.getElementById("run-command").textContent;
  const status = document.getElementById("copy-status");
  try {
    await navigator.clipboard.writeText(command);
    status.textContent = "命令已复制";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(document.getElementById("run-command"));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = "请按 Ctrl+C 或 ⌘C 复制已选中的命令";
  }
});
