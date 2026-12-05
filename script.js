const navLinks = document.querySelectorAll(".nav-link");
const pages = document.querySelectorAll(".page");
const pageTitle = document.getElementById("page-title");

const titles = {
  dashboard: "داشبورد اصلی",
  analysis: "تحلیل تصویر شبکیه",
  comparison: "مقایسه مدل‌ها",
  explainability: "هوش مصنوعی توضیح‌پذیر",
  about: "درباره پروژه",
};

// تغییر صفحه
function showPage(pageId) {
  const targetPage = document.getElementById(pageId);

  if (!targetPage) return;

  pages.forEach((page) => {
    page.classList.toggle("active", page.id === pageId);
  });

  navLinks.forEach((link) => {
    link.classList.toggle("active", link.dataset.page === pageId);
  });

  pageTitle.textContent = titles[pageId] || "Glaucoma AI";

  window.scrollTo({ top: 0, behavior: "smooth" });
}

navLinks.forEach((link) => {
  link.addEventListener("click", () => {
    showPage(link.dataset.page);
  });
});

// دکمه‌های انتقال به صفحه تحلیل
document.querySelectorAll("[data-go]").forEach((button) => {
  button.addEventListener("click", () => {
    showPage(button.dataset.go);
  });
});

// عناصر بارگذاری تصویر
const dropZone = document.getElementById("drop-zone");
const previewImg = document.getElementById("preview-img");
const previewPlaceholder = document.querySelector(".preview-placeholder");
const fileInfo = document.getElementById("file-info");
const modelSelect = document.getElementById("model-select");
const imageCount = document.getElementById("image-count");

const analyzeButton = document.getElementById("analyze-btn");
const imageInput = document.getElementById("image-input");
const analysisMessage = document.getElementById("analysis-message");

analyzeButton.addEventListener("click", async () => {
    const file = imageInput.files?.[0];

    if (!file) {
        analysisMessage.textContent = "ابتدا یک تصویر انتخاب کن.";
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    analyzeButton.disabled = true;
    analysisMessage.textContent = "در حال تحلیل تصویر با ResNet18...";

    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            body: formData
        });

        const result = await response.json();

        if (!response.ok) {
            throw new Error(result.detail || "خطا در تحلیل تصویر");
        }

        const probabilities = Object.entries(result.probabilities)
            .map(([label, value]) =>
                `${label}: ${(value * 100).toFixed(2)}%`
            )
            .join("\n");

        analysisMessage.textContent =
            `کلاس پیش‌بینی‌شده: ${result.predicted_label}\n` +
            `زمان تحلیل: ${result.inference_time_ms} ms\n\n` +
            `${probabilities}\n\n` +
            result.warning;

    } catch (error) {
        analysisMessage.textContent =
            `خطا: ${error.message}\n` +
            "بررسی کن که بک‌اند در حال اجرا باشد.";
    } finally {
        analyzeButton.disabled = false;
    }
});

let currentImageUrl = null;
let uploadedCount = 0;

function formatFileSize(bytes) {
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }

  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function loadImage(file) {
  if (!file) return;

  const allowedTypes = ["image/jpeg", "image/png", "image/webp"];

  if (!allowedTypes.includes(file.type)) {
    analysisMessage.textContent =
      "فرمت فایل معتبر نیست. لطفاً تصویر JPG، PNG یا WEBP انتخاب کن.";
    return;
  }

  if (file.size > 15 * 1024 * 1024) {
    analysisMessage.textContent =
      "حجم تصویر بیش از ۱۵ مگابایت است. یک تصویر کوچک‌تر انتخاب کن.";
    return;
  }

  const reader = new FileReader();

  reader.onload = (event) => {
    const temporaryImage = new Image();

    temporaryImage.onload = () => {
      // حذف پیش‌نمایش قبلی از حافظه
      if (currentImageUrl) {
        URL.revokeObjectURL(currentImageUrl);
      }

      currentImageUrl = URL.createObjectURL(file);

      previewImg.src = currentImageUrl;
      previewImg.classList.remove("hidden");
      previewPlaceholder.classList.add("hidden");

      fileInfo.textContent = `نام فایل: ${file.name} | حجم: ${formatFileSize(
        file.size
      )} | ابعاد: ${temporaryImage.naturalWidth} × ${
        temporaryImage.naturalHeight
      }`;

      fileInfo.classList.remove("hidden");

      analyzeBtn.disabled = false;

      analysisMessage.textContent =
        "تصویر بارگذاری شد؛ مدل تشخیص هنوز متصل نیست.";

      uploadedCount += 1;
      imageCount.textContent = String(uploadedCount).padStart(2, "0");
    };

    temporaryImage.onerror = () => {
      analysisMessage.textContent =
        "خواندن تصویر ممکن نشد. لطفاً فایل دیگری انتخاب کن.";
    };

    temporaryImage.src = event.target.result;
  };

  reader.onerror = () => {
    analysisMessage.textContent = "خطا در خواندن فایل تصویر.";
  };

  reader.readAsDataURL(file);
}

imageInput.addEventListener("change", () => {
  const file = imageInput.files[0];

  if (file) {
    loadImage(file);
  }
});

// پشتیبانی از کشیدن و رها کردن تصویر
dropZone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropZone.classList.add("drag-over");
});

dropZone.addEventListener("dragleave", () => {
  dropZone.classList.remove("drag-over");
});

dropZone.addEventListener("drop", (event) => {
  event.preventDefault();
  dropZone.classList.remove("drag-over");

  const file = event.dataTransfer.files[0];

  if (file) {
    loadImage(file);
  }
});

// تغییر مدل انتخابی
modelSelect.addEventListener("change", () => {
  const modelName =
    modelSelect.value === "mobilenet" ? "MobileNetV2" : "ResNet50";

  analysisMessage.textContent = `مدل انتخاب‌شده: ${modelName}. برای اجرای تحلیل واقعی باید مدل آموزش‌دیده متصل شود.`;
});

// فعلاً تحلیل واقعی اجرا نمی‌شود
analyzeBtn.addEventListener("click", () => {
  const modelName =
    modelSelect.value === "mobilenet" ? "MobileNetV2" : "ResNet50";

  analysisMessage.textContent = `تصویر آماده است، اما ${modelName} هنوز به برنامه متصل نشده است. این نسخه فقط پیش‌نمایش تصویر را ارائه می‌کند.`;

  alert(
    "این نسخه رابط کاربری است. برای پیش‌بینی واقعی باید مدل آموزش‌دیده و کد پردازش آن متصل شوند."
  );
});

// آزاد کردن منبع تصویر هنگام بستن صفحه
window.addEventListener("beforeunload", () => {
  if (currentImageUrl) {
    URL.revokeObjectURL(currentImageUrl);
  }
});


const API_URL = "http://127.0.0.1:8000";

const analyzeBtn = document.getElementById("analyze-btn");
const imageInput = document.getElementById("image-input");
const message = document.getElementById("analysis-message");

if (analyzeBtn && imageInput) {
    analyzeBtn.addEventListener("click", async (event) => {
        event.preventDefault();

        const file = imageInput.files?.[0];

        if (!file) {
            if (message) message.textContent = "ابتدا تصویر شبکیه را انتخاب کن.";
            return;
        }

        const allowedTypes = ["image/jpeg", "image/png", "image/webp"];

        if (!allowedTypes.includes(file.type)) {
            if (message) message.textContent = "فرمت تصویر باید JPG، PNG یا WebP باشد.";
            return;
        }

        const formData = new FormData();
        formData.append("file", file);

        analyzeBtn.disabled = true;
        const originalText = analyzeBtn.textContent;
        analyzeBtn.textContent = "در حال تحلیل...";

        if (message) message.textContent = "تصویر در حال ارسال به مدل است...";

        try {
            const response = await fetch(`${API_URL}/predict`, {
                method: "POST",
                body: formData
            });

            const result = await response.json();

            if (!response.ok) {
                throw new Error(result.detail || "تحلیل تصویر ناموفق بود.");
            }

            const probabilities = Object.entries(result.probabilities)
                .map(([label, value]) =>
                    `${label}: ${(value * 100).toFixed(2)}%`
                )
                .join("\n");

            if (message) {
                message.textContent =
                    `نتیجه: ${result.predicted_label}\n` +
                    `زمان تحلیل: ${result.inference_time_ms} میلی‌ثانیه\n\n` +
                    `امتیازهای مدل:\n${probabilities}\n\n` +
                    result.warning;
                message.style.whiteSpace = "pre-line";
            }

            console.log("PAPILA prediction:", result);

        } catch (error) {
            console.error(error);

            if (message) {
                message.textContent =
                    `خطا در اتصال به مدل: ${error.message}\n` +
                    "بررسی کن که سرور FastAPI همچنان در حال اجرا باشد.";
            }
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.textContent = originalText;
        }
    });
}
