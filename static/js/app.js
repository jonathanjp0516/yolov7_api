// static/js/app.js

const fileInput = document.getElementById("file-input");
const selectBtn = document.getElementById("select-btn");
const statusEl = document.getElementById("status");
const mainImage = document.getElementById("main-image");
const thumbList = document.getElementById("thumb-list");

const versionChip = document.getElementById("version-chip");
const changelogOverlay = document.getElementById("changelog-overlay");
const changelogClose = document.getElementById("changelog-close");

const classCountEl = document.getElementById("class-count");
const classExamplesEl = document.getElementById("class-examples");

// 病灶顯示區
const detectedLesionsEl = document.getElementById("detected-lesions");

let images = [];
let currentIndex = -1;

// 版本號 → 顯示更新日誌
versionChip.onclick = () => {
  changelogOverlay.style.display = "flex";
};
changelogClose.onclick = () => {
  changelogOverlay.style.display = "none";
};
changelogOverlay.onclick = (e) => {
  if (e.target === changelogOverlay) {
    changelogOverlay.style.display = "none";
  }
};

// 「選擇圖片進行偵測」按鈕
selectBtn.onclick = () => {
  fileInput.value = "";
  fileInput.click();
};

// 檔案選擇後，逐張丟到 /predict
fileInput.onchange = async (event) => {
  const files = event.target.files;
  if (!files || files.length === 0) {
    statusEl.textContent = "未選擇任何檔案";
    return;
  }

  images = [];
  currentIndex = -1;
  renderGallery();

  statusEl.textContent = "偵測中，共 " + files.length + " 張圖片…";

  for (let i = 0; i < files.length; i++) {
    const file = files[i];
    const formData = new FormData();
    formData.append("file", file);

    statusEl.textContent =
      "偵測 (" + (i + 1) + "/" + files.length + ")：" + file.name;

    const resp = await fetch("/predict", {
      method: "POST",
      body: formData,
    });

    if (!resp.ok) {
      console.error("predict error", resp.status);
      continue;
    }

    // ⭐ 先從 header 拿到這張圖的病灶
    const lesionsHeader = resp.headers.get("X-Detected-Lesions") || "";
    const lesions =
      lesionsHeader
        .split(",")
        .map((s) => s.trim())
        .filter((s) => s.length > 0) || [];

    // 再讀圖片本身
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);

    images.push({ name: file.name, url, lesions });
    renderGallery(images.length - 1);
  }

  // 通知後端這一輪結束，可以重置 detectX
  fetch("/reset_detect_session");
  statusEl.textContent = "偵測完成，共 " + images.length + " 張圖片";
};

// 依照目前 index 更新主圖 + 縮圖 + 病灶
function renderGallery(selectIndex) {
  if (images.length === 0) {
    mainImage.src = "";
    thumbList.innerHTML =
      '<div class="thumb-empty">尚未有任何偵測結果</div>';
    currentIndex = -1;
    detectedLesionsEl.textContent = "尚未偵測";
    return;
  }

  if (typeof selectIndex === "number") {
    currentIndex = selectIndex;
  } else if (currentIndex === -1) {
    currentIndex = 0;
  }

  mainImage.src = images[currentIndex].url;
  statusEl.textContent = currentIndex + 1 + " / " + images.length;

  // 根據「目前那張」顯示病灶
  const lesions = images[currentIndex].lesions || [];
  if (!lesions.length) {
    detectedLesionsEl.textContent = "None";
  } else {
    detectedLesionsEl.textContent = lesions.join("、");
  }

  // 重建縮圖列表
  thumbList.innerHTML = "";
  images.forEach((img, idx) => {
    const item = document.createElement("div");
    item.className = "thumb-item" + (idx === currentIndex ? " active" : "");
    item.onclick = () => {
      currentIndex = idx;
      renderGallery();
    };

    const thumbImg = document.createElement("img");
    thumbImg.src = img.url;

    const nameDiv = document.createElement("div");
    nameDiv.className = "thumb-name";
    nameDiv.textContent = img.name;

    item.appendChild(thumbImg);
    item.appendChild(nameDiv);
    thumbList.appendChild(item);
  });
}

/* 鍵盤 ↑ / ↓ 切換上一張 / 下一張 */
document.addEventListener("keydown", (e) => {
  if (!images.length) return;

  if (e.key === "ArrowUp") {
    e.preventDefault();
    if (currentIndex > 0) {
      currentIndex -= 1;
      renderGallery();
    }
  } else if (e.key === "ArrowDown") {
    e.preventDefault();
    if (currentIndex < images.length - 1) {
      currentIndex += 1;
      renderGallery();
    }
  }
});

// 讀取模型可偵測類別資訊（原本就有的功能）
(async function loadClassesInfo() {
  try {
    const resp = await fetch("/classes");
    if (!resp.ok) return;

    const data = await resp.json();
    const numClasses = data.num_classes;
    let names = data.classes;

    if (!Array.isArray(names)) {
      names = Object.values(names);
    }

    classCountEl.textContent = numClasses;
    const examples = names.slice(0, 10).join(", ");
    classExamplesEl.textContent = examples + (names.length > 10 ? " ..." : "");
  } catch (err) {
    console.error(err);
    classCountEl.textContent = "?";
    classExamplesEl.textContent = "取得失敗";
  }
})();
