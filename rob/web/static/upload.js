/* Drag and drop on the upload screen.*/

(() => {
  "use strict";

  const SVG = "http://www.w3.org/2000/svg";

  const zone = document.querySelector(".dropzone");
  const field = document.getElementById("arquivos");
  const list = document.getElementById("escolhidos");
  const count = document.getElementById("contagem");
  if (!zone || !field || !list || !count) return;

  /* Dropping a file anywhere else on the page makes the browser navigate to
     it — which wipes the page, and the work with it. */
  for (const event of ["dragover", "drop"]) {
    document.addEventListener(event, (e) => e.preventDefault());
  }

  const icon = () => {
    const svg = document.createElementNS(SVG, "svg");
    svg.setAttribute("class", "chosen__icon");
    svg.setAttribute("width", "18");
    svg.setAttribute("height", "22");
    svg.setAttribute("viewBox", "0 0 18 22");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("focusable", "false");
    for (const d of ["M1 1h10l6 6v14H1z", "M11 1v6h6"]) {
      const path = document.createElementNS(SVG, "path");
      path.setAttribute("d", d);
      path.setAttribute("fill", "none");
      path.setAttribute("stroke", "currentColor");
      path.setAttribute("stroke-width", "2");
      svg.appendChild(path);
    }
    return svg;
  };

  const describe = () => {
    const files = field.files ? Array.from(field.files) : [];
    list.replaceChildren();

    zone.classList.toggle("dropzone--filled", files.length > 0);

    for (const file of files) {
      const item = document.createElement("li");
      item.className = "chosen__item";
      const name = document.createElement("span");
      name.className = "chosen__name";
      name.textContent = file.name;
      name.title = file.name;
      item.append(icon(), name);
      list.appendChild(item);
    }

    /* The count exists only for whoever hears the page: on screen the list
       is already the answer, and repeating it in text would be noise. */
    count.textContent =
      files.length === 0
        ? ""
        : files.length === 1
          ? "1 arquivo escolhido"
          : `${files.length} arquivos escolhidos`;
  };

  zone.addEventListener("dragenter", () => zone.classList.add("dropzone--over"));
  zone.addEventListener("dragover", () => zone.classList.add("dropzone--over"));

  /* dragleave also fires when moving over a child of the area. Without this
     guard the border flickers as the cursor crosses the button inside. */
  zone.addEventListener("dragleave", (e) => {
    if (!zone.contains(e.relatedTarget)) zone.classList.remove("dropzone--over");
  });

  zone.addEventListener("drop", (e) => {
    e.preventDefault();
    zone.classList.remove("dropzone--over");
    try {
      field.files = e.dataTransfer.files;
    } catch {
      count.textContent = "Este navegador não aceita arrastar. Use o botão.";
      return;
    }
    describe();
  });

  field.addEventListener("change", describe);
})();
