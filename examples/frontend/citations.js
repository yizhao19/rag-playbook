/**
 * 前端引用渲染：把答案中的 [1][2] 编号渲染为可点击角标，
 * 点击后高亮下方对应引用片段。配合 /ask 返回的 citations 使用。
 */
export function renderAnswerWithCitations(answerText, citations, container) {
  const html = answerText.replace(/\[(\d+)\]/g, (match, num) => {
    const cite = citations[Number(num) - 1];
    if (!cite) return match;
    return `<sup class="cite" data-index="${num}" title="${cite.doc_id}">[${num}]</sup>`;
  });
  container.innerHTML = `
    <div class="answer">${html}</div>
    <ol class="citations">
      ${citations.map((c) => `<li id="cite-${c.index}"><code>${c.citation_id}</code></li>`).join('')}
    </ol>`;
  container.querySelectorAll('.cite').forEach((el) => {
    el.addEventListener('click', () => {
      document.getElementById(`cite-${el.dataset.index}`)
        ?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });
  });
}
