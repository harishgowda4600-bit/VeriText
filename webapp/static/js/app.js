function toggleSidebar() {
    const sidebar = document.getElementById("sidebar");
    const overlay = document.getElementById("sidebarOverlay");

    if (sidebar) {
        sidebar.classList.toggle("open");
    }

    if (overlay) {
        overlay.classList.toggle("open");
    }
}


document.addEventListener("keydown", function (event) {
    if (event.key === "Escape") {
        const sidebar = document.getElementById("sidebar");
        const overlay = document.getElementById("sidebarOverlay");

        if (sidebar && sidebar.classList.contains("open")) {
            sidebar.classList.remove("open");
            if (overlay) overlay.classList.remove("open");
        }
    }
});


// Display selected file name and support drag-and-drop
const fileInput = document.getElementById("fileInput");
const uploadZone = document.getElementById("uploadZone");

function updateSelectedFileName(files) {
    const display = document.getElementById("fileName");
    if (!display) return;

    const fileName = files && files.length ? files[0].name : "";
    display.textContent = fileName ? "Selected: " + fileName : "";
}

if (fileInput) {
    fileInput.addEventListener("change", function () {
        updateSelectedFileName(this.files);
    });
}

if (uploadZone && fileInput) {
    ["dragenter", "dragover"].forEach(function (eventName) {
        uploadZone.addEventListener(eventName, function (event) {
            event.preventDefault();
            event.stopPropagation();
            uploadZone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach(function (eventName) {
        uploadZone.addEventListener(eventName, function (event) {
            event.preventDefault();
            event.stopPropagation();
            uploadZone.classList.remove("drag-over");
        });
    });

    uploadZone.addEventListener("drop", function (event) {
        const droppedFiles = event.dataTransfer && event.dataTransfer.files;
        if (droppedFiles && droppedFiles.length) {
            fileInput.files = droppedFiles;
            updateSelectedFileName(droppedFiles);
        }
    });
}


// Count words, characters, and show 30-word readiness indicator
function updateWordCount() {
    const textArea = document.getElementById("analysisText");
    if (!textArea) return;

    const text = textArea.value.trim();
    const wordCount = text ? text.split(/\s+/).length : 0;
    const characterCount = textArea.value.length;

    const wordDisplay = document.getElementById("wordCount");
    const characterDisplay = document.getElementById("characterCount");
    const readiness = document.getElementById("wordReadiness");

    if (wordDisplay) {
        wordDisplay.textContent = wordCount + (wordCount === 1 ? " word" : " words");
    }

    if (characterDisplay) {
        characterDisplay.textContent = characterCount + (characterCount === 1 ? " character" : " characters");
    }

    if (readiness) {
        readiness.className = "readiness-pill";

        if (wordCount === 0) {
            readiness.classList.add("readiness-empty");
            readiness.textContent = "Min 30 words required";
        } else if (wordCount < 30) {
            const remaining = 30 - wordCount;
            readiness.classList.add("readiness-short");
            readiness.textContent = remaining + " more word" + (remaining === 1 ? "" : "s") + " needed";
        } else {
            readiness.classList.add("readiness-ready");
            readiness.textContent = "Ready for model analysis";
        }
    }
}

function clearAnalysisText() {
    const textArea = document.getElementById("analysisText");
    const filenameInput = document.getElementById("filenameInput");
    const filenameChip = document.getElementById("activeFilenameChip");

    if (textArea) {
        textArea.value = "";
        textArea.focus();
    }

    if (filenameInput) {
        filenameInput.value = "Pasted Text";
    }

    if (filenameChip) {
        filenameChip.remove();
    }

    updateWordCount();
}


const analysisText = document.getElementById("analysisText");

if (analysisText) {
    analysisText.addEventListener("input", updateWordCount);
    updateWordCount();
}


// Show loading state on form submission
["extractForm", "predictForm"].forEach(function (formId) {
    const form = document.getElementById(formId);
    if (!form) return;

    form.addEventListener("submit", function () {
        const submitBtn = form.querySelector('button[type="submit"]');
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.classList.add("btn-loading");
            const loadingText = submitBtn.getAttribute("data-loading-text");
            if (loadingText) {
                submitBtn.textContent = loadingText;
            }
        }
    });
});


// Confirm history deletion
function confirmDelete() {
    return confirm("Are you sure you want to delete this history record?");
}
