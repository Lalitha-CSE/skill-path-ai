/* Skill Path AI — Frontend interactivity (knowledge base + PDF/RAG) */

(function () {
  "use strict";

  const form = document.getElementById("ask-form");
  const input = document.getElementById("question-input");
  const askButton = document.getElementById("ask-button");
  const charHint = document.getElementById("char-hint");
  const loader = document.getElementById("loader");
  const loaderText = document.getElementById("loader-text");
  const errorMessage = document.getElementById("error-message");
  const resultCard = document.getElementById("result");
  const noMatchCard = document.getElementById("no-match");

  const scorePill = document.getElementById("score-pill");
  const sourcePill = document.getElementById("source-pill");
  const resultTopic = document.getElementById("result-topic");
  const resultAnswer = document.getElementById("result-answer");
  const resultWarning = document.getElementById("result-warning");
  const resultSources = document.getElementById("result-sources");
  const noMatchMessage = document.getElementById("no-match-message");

  const sourceKnowledge = document.getElementById("source-knowledge");
  const sourcePdf = document.getElementById("source-pdf");
  const pdfInput = document.getElementById("pdf-input");
  const pdfStatus = document.getElementById("pdf-status");

  const MAX_LENGTH = 1000;
  let currentSource = "knowledge";
  let uploadedPdf = null; // { name, chunks }

  const summarizeButton = document.getElementById("summarize-pdf-button");
  const summaryLoader = document.getElementById("summary-pdf-loader");
  const summaryLoaderText = document.getElementById("summary-pdf-loader-text");
  const summaryError = document.getElementById("summary-pdf-error");
  const summaryResult = document.getElementById("summary-pdf-result");
  const summaryResultTopic = document.getElementById("summary-pdf-result-topic");
  const summaryPointsPill = document.getElementById("summary-pdf-points-pill");
  const summarySummary = document.getElementById("summary-pdf-summary");
  const downloadButton = document.getElementById("download-summary-button");
  const analyticsButton = document.getElementById("analytics-pdf-button");
  const analyticsResult = document.getElementById("pdf-analytics");
  const quizButton = document.getElementById("quiz-pdf-button");
  const quizResult = document.getElementById("pdf-quiz");
  const clearButton = document.getElementById("clear-pdf-button");

  const searchInput = document.getElementById("search-pdf-input");
  const searchButton = document.getElementById("search-pdf-button");
  const searchError = document.getElementById("search-pdf-error");
  const searchResults = document.getElementById("search-pdf-results");
  const searchResultsTopic = document.getElementById("search-pdf-result-topic");
  const searchCountPill = document.getElementById("search-pdf-count-pill");
  const searchResultsList = document.getElementById("search-pdf-list");

  let lastSummary = null; // { document, summary, points }

  // Character counter
  input.addEventListener("input", function () {
    const remaining = MAX_LENGTH - input.value.length;
    charHint.textContent = input.value.length + " / " + MAX_LENGTH + " characters";
    charHint.style.color = remaining < 50 ? "#fb7185" : "var(--text-muted)";
    clearError();
  });

  // Chip buttons fill the input
  document.querySelectorAll(".chip").forEach(function (chip) {
    chip.addEventListener("click", function () {
      const question = chip.getAttribute("data-q") || "";
      input.value = question;
      input.dispatchEvent(new Event("input"));
      input.focus();
    });
  });

  function showLoader(show, text) {
    loader.style.display = show ? "flex" : "none";
    askButton.disabled = show;
    askButton.textContent = show ? "Searching..." : "Ask";
    if (text && loaderText) loaderText.textContent = text;
  }

  function clearError() {
    errorMessage.style.display = "none";
    errorMessage.textContent = "";
  }

  function setError(message) {
    errorMessage.textContent = message;
    errorMessage.style.display = "block";
  }

  function hideResults() {
    resultCard.classList.add("hidden");
    noMatchCard.classList.add("hidden");
  }

  function updatePlaceholder() {
    input.placeholder =
      currentSource === "pdf"
        ? "e.g. What does this document say about machine learning?"
        : "e.g. What is overfitting in machine learning?";
  }

  function setSource(source) {
    currentSource = source;
    sourceKnowledge.classList.toggle("active", source === "knowledge");
    sourcePdf.classList.toggle("active", source === "pdf");
    if (source === "pdf" && !uploadedPdf) {
      setError("Please upload a PDF first.");
      return;
    }
    if (source === "pdf" && uploadedPdf) {
      clearError();
      updatePlaceholder();
      return;
    }
    clearError();
    updatePlaceholder();
  }

  // Source selector
  sourceKnowledge.addEventListener("click", function () { setSource("knowledge"); });
  sourcePdf.addEventListener("click", function () { setSource("pdf"); });

  // PDF upload
  async function warmupModel() {
    showLoader(true, "Preparing embedding model (one-time setup)...");
    try {
      const response = await fetch("/api/warmup", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await response.json();
      if (!response.ok) {
        throw new Error(data.error || "Warmup failed.");
      }
      return true;
    } catch (err) {
      const msg = isNetworkError(err)
        ? "Unable to reach the server. Make sure Flask is running."
        : err.message || "Warmup failed.";
      setError(msg);
      return false;
    } finally {
      showLoader(false, "Finding the most relevant note...");
    }
  }

  function isNetworkError(err) {
    if (!err) return false;
    const message = String(err.message || err);
    return (
      message.includes("Failed to fetch") ||
      message.includes("NetworkError") ||
      err instanceof TypeError
    );
  }

  async function uploadPdf(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) {
      pdfStatus.textContent = "Please choose a PDF file.";
      pdfStatus.style.color = "var(--danger)";
      return;
    }
    if (file.size > 5 * 1024 * 1024) {
      pdfStatus.textContent = "PDF is too large (maximum 5 MB).";
      pdfStatus.style.color = "var(--danger)";
      return;
    }

    const formData = new FormData();
    formData.append("pdf", file);

    // Pre-load the embedding model so the upload request doesn't have to
    // pay the one-time model-download/load cost mid-request.
    await warmupModel();

    showLoader(true, "Uploading and processing PDF...");
    try {
      const response = await fetch("/api/upload-pdf", {
        method: "POST",
        body: formData,
      });

      let data;
      try {
        data = await response.json();
      } catch (parseErr) {
        throw new Error(
          "Server returned an invalid response. It may have run out of memory."
        );
      }

      if (!response.ok) {
        throw new Error(data.error || "Upload failed.");
      }
      uploadedPdf = { name: data.document, chunks: data.chunks };
      pdfStatus.textContent = "Uploaded: " + data.document + " (" + data.chunks + " chunks)";
      pdfStatus.style.color = "var(--success)";
      sourcePdf.disabled = false;
       summarizeButton.disabled = false;
       analyticsButton.disabled = false;
       quizButton.disabled = false;
       searchButton.disabled = false;
      clearButton.disabled = false;
      setSource("pdf");
    } catch (err) {
      uploadedPdf = null;
      summarizeButton.disabled = true;
      searchButton.disabled = true;
      clearButton.disabled = true;
      const msg = isNetworkError(err)
        ? "Network error while uploading. The server may have run out of memory while loading the embedding model. Try clicking 'Uploaded PDF' to initialize, then upload again."
        : err.message || "Upload failed.";
      pdfStatus.textContent = "Upload failed.";
      pdfStatus.style.color = "var(--danger)";
      setError(msg);
    } finally {
      showLoader(false, "Finding the most relevant note...");
    }
  }

  pdfInput.addEventListener("change", function (event) {
    const file = event.target.files && event.target.files[0];
    if (file) uploadPdf(file);
  });

  // Drag-and-drop on the drop area
  const dropZone = document.querySelector(".pdf-drop");
  if (dropZone) {
    dropZone.addEventListener("dragover", function (event) {
      event.preventDefault();
      dropZone.classList.add("dragover");
    });
    dropZone.addEventListener("dragleave", function () {
      dropZone.classList.remove("dragover");
    });
    dropZone.addEventListener("drop", function (event) {
      event.preventDefault();
      dropZone.classList.remove("dragover");
    const file = event.dataTransfer.files && event.dataTransfer.files[0];
    if (file) uploadPdf(file);
  });

  summarizeButton.addEventListener("click", function () {
    if (!uploadedPdf) {
      setError("Please upload a PDF first.");
      return;
    }
    summarizePdf();
  });

  quizButton.addEventListener("click", function () {
    if (!uploadedPdf) {
      setError("Please upload a PDF first.");
      return;
    }
    generateQuiz();
  });
  analyticsButton.addEventListener("click", function () {
    if (!uploadedPdf) {
      setError("Please upload a PDF first.");
      return;
    }
    pdfAnalytics();
  });

  downloadButton.addEventListener("click", function () {
    if (!lastSummary) return;
    var lines = [];
    lines.push("PDF Summary - " + lastSummary.document);
    lines.push("========================================");
    lines.push("");
    lastSummary.points.forEach(function (p, i) {
      var page = p.page !== undefined ? " (page " + p.page + ")" : "";
      lines.push((i + 1) + ". " + p.text + page);
    });
    lines.push("");
    lines.push("Total points: " + lastSummary.points.length);

    var blob = new Blob([lines.join("\n")], { type: "text/plain;charset=utf-8" });
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = lastSummary.document.replace(/[^a-z0-9]/gi, "_") + "_summary.txt";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  });

  searchButton.addEventListener("click", function () {
    const query = (searchInput.value || "").trim();
    if (!query) {
      searchError.textContent = "Please enter a search term.";
      searchError.style.display = "block";
      searchInput.focus();
      return;
    }
    searchPdf(query);
  });

  searchInput.addEventListener("input", function () {
    searchError.style.display = "none";
    searchError.textContent = "";
    if ((searchInput.value || "").trim()) {
      hideSearchResults();
    }
  });

  clearButton.addEventListener("click", function () {
    clearPdf();
  });
  }

  function renderResult(data) {
    hideResults();

    if (data.error) {
      setError(data.error || "Unable to process your question.");
      showLoader(false);
      return;
    }

    if (!data.match_found) {
      noMatchMessage.textContent =
        data.answer || "No relevant information was found for your question.";
      noMatchCard.classList.remove("hidden");
      showLoader(false);
      return;
    }

    const note = data.note || {};
    scorePill.textContent = "Score: " + (data.score_percent !== undefined ? data.score_percent + "%" : "—");
    sourcePill.textContent = "Source: " + (note.topic || "—");
    resultTopic.textContent = note.topic || "Unknown topic";
    resultAnswer.textContent = data.answer || "";

    // Show PDF chunk sources when present (page number, relevance, source text).
    if (data.sources && data.sources.length) {
      const parts = data.sources.map(function (s) {
        const pct = Math.round((s.similarity || 0) * 100);
        const page = s.page !== undefined ? "page " + s.page : "";
        const text = s.text || "";
        const snippet = text.length > 120 ? text.slice(0, 120) + "…" : text;
        return (
          "Chunk " +
          s.chunk_index +
          " (" +
          page +
          ", relevance " +
          pct +
          "%): \"" +
          snippet +
          "\""
        );
      });
      resultSources.textContent = "Sources: " + parts.join(" | ");
      resultSources.classList.remove("hidden");
    } else {
      resultSources.textContent = "";
      resultSources.classList.add("hidden");
    }

    const warning = data.warning || "";
    if (warning) {
      resultWarning.textContent = warning;
      resultWarning.style.display = "block";
    } else {
      resultWarning.style.display = "none";
    }

    resultCard.classList.remove("hidden");
    showLoader(false);
    input.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function summarizePdf() {
    hideSummaryResults();
    summaryError.style.display = "none";
    summaryError.textContent = "";
    summaryLoader.style.display = "flex";
    summarizeButton.disabled = true;

    try {
      const response = await fetch("/api/summary-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_points: 5 }),
      });

      let data;
      try {
        data = await response.json();
      } catch (parseErr) {
        throw new Error("Server returned an invalid response.");
      }

      summaryLoader.style.display = "none";
      summarizeButton.disabled = false;

      if (!response.ok) {
        if (data && data.error) {
          summaryError.textContent = data.error;
        } else {
          summaryError.textContent = "Server error (status " + response.status + ").";
        }
        summaryError.style.display = "block";
        return;
      }

      renderSummary(data);
    } catch (err) {
      summaryLoader.style.display = "none";
      summarizeButton.disabled = false;
      summaryError.textContent =
        isNetworkError(err)
          ? "Unable to reach the server. Make sure Flask is running."
          : err.message || "Summarize failed.";
      summaryError.style.display = "block";
      console.error("[Skill Path AI] Summarize error:", err);
    }
  }

  async function pdfAnalytics() {
    analyticsResult.style.display = "none";
    analyticsResult.textContent = "";
    analyticsButton.disabled = true;
    try {
      const response = await fetch("/api/pdf-analytics", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await response.json();
      analyticsButton.disabled = false;
      if (!response.ok) {
        setError(data && data.error ? data.error : "Analytics failed.");
        return;
      }
      var html = "<strong>" + (data.document || "PDF") + " Analytics</strong><br/>";
      html += "Pages: " + data.pages + " &nbsp;|&nbsp; Words: " + data.words + " &nbsp;|&nbsp; Chars: " + data.characters + " &nbsp;|&nbsp; Avg words/page: " + data.avg_words_per_page + "<br/>";
      if (data.top_words && data.top_words.length) {
        html += "Top words: " + data.top_words.map(function (w) { return w.word + " (" + w.count + ")"; }).join(", ");
      }
      analyticsResult.innerHTML = html;
      analyticsResult.style.display = "block";
    } catch (err) {
      analyticsButton.disabled = false;
      setError(err.message || "Analytics failed.");
    }
  }
  async function generateQuiz() {
    quizResult.style.display = "none";
    quizResult.textContent = "";
    quizButton.disabled = true;
    try {
      const response = await fetch("/api/generate-quiz", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ num_questions: 5 }),
      });
      const data = await response.json();
      quizButton.disabled = false;
      if (!response.ok) {
        setError(data && data.error ? data.error : "Quiz generation failed.");
        return;
      }
      if (data.error) {
        setError(data.error);
        return;
      }
      renderQuiz(data);
    } catch (err) {
      quizButton.disabled = false;
      setError(err.message || "Quiz generation failed.");
    }
  }

  function renderQuiz(data) {
    var questions = data.questions || [];
    quizResult.textContent = "";
    if (!questions.length) {
      var emptyMsg = document.createElement("p");
      emptyMsg.textContent = "No quiz questions could be generated.";
      quizResult.appendChild(emptyMsg);
      quizResult.style.display = "block";
      return;
    }

    var title = document.createElement("strong");
    title.textContent = "Quiz - " + (data.document || "PDF");
    quizResult.appendChild(title);
    quizResult.appendChild(document.createElement("br"));

    var scoreEl = document.createElement("div");
    scoreEl.id = "quiz-score";
    scoreEl.style.marginTop = "8px";
    scoreEl.style.fontWeight = "bold";
    quizResult.appendChild(scoreEl);

    var form = document.createElement("form");
    form.id = "quiz-form";
    form.style.marginTop = "6px";

    questions.forEach(function (q, qi) {
      var qDiv = document.createElement("div");
      qDiv.className = "quiz-question";

      var qNum = document.createElement("strong");
      qNum.textContent = (qi + 1) + ". ";
      qDiv.appendChild(qNum);

      var qText = document.createElement("span");
      qText.textContent = q.question;
      qDiv.appendChild(qText);
      qDiv.appendChild(document.createElement("br"));

      q.options.forEach(function (opt, oi) {
        var label = document.createElement("label");
        var input = document.createElement("input");
        input.type = "radio";
        input.name = "q" + qi;
        input.value = String(oi);
        input.dataset.qi = qi;
        input.dataset.oi = oi;
        label.appendChild(input);
        var optText = document.createElement("span");
        optText.textContent = " " + opt;
        label.appendChild(optText);
        qDiv.appendChild(label);
        qDiv.appendChild(document.createElement("br"));
      });

      qDiv.appendChild(document.createElement("br"));
      form.appendChild(qDiv);
    });

    var submitBtn = document.createElement("button");
    submitBtn.type = "button";
    submitBtn.id = "submit-quiz-btn";
    submitBtn.className = "btn btn-secondary";
    submitBtn.textContent = "Submit Quiz";
    form.appendChild(submitBtn);

    quizResult.appendChild(form);
    quizResult.style.display = "block";

    var submitted = false;
    submitBtn.addEventListener("click", function () {
      if (submitted) {
        return;
      }
      submitted = true;
      submitBtn.disabled = true;

      var score = 0;
      questions.forEach(function (q, qi) {
        var selected = form.querySelector('input[name="q' + qi + '"]:checked');
        var val = selected ? parseInt(selected.value, 10) : -1;
        var isCorrect = val === q.correct_index;
        if (isCorrect) {
          score++;
        }
        // Highlight options for this question.
        var inputs = form.querySelectorAll('input[name="q' + qi + '"]');
        inputs.forEach(function (inp) {
          var lab = inp.parentElement;
          if (parseInt(inp.value, 10) === q.correct_index) {
            lab.classList.add("quiz-correct");
          } else if (selected && inp === selected && !isCorrect) {
            lab.classList.add("quiz-incorrect");
          }
        });
      });
      scoreEl.textContent = "Score: " + score + " / " + questions.length;
    });
  }
  function hideSummaryResults() {
    summaryResult.classList.add("hidden");
    summaryError.classList.add("hidden");
    summaryError.textContent = "";
    lastSummary = null;
    downloadButton.disabled = true;
    downloadButton.style.display = "none";
  }

  function renderSummary(data) {
    hideSummaryResults();

    if (data.error) {
      summaryError.textContent = data.error || "Unable to summarize the PDF.";
      summaryError.style.display = "block";
      summaryLoader.style.display = "none";
      return;
    }

    if (!data.match_found) {
      summaryError.textContent =
        data.error || "No content found to summarize.";
      summaryError.style.display = "block";
      summaryLoader.style.display = "none";
      return;
    }

    const pointsCount = data.points_count !== undefined ? data.points_count : 0;
    summaryPointsPill.textContent = "Points: " + pointsCount;
    summaryResultTopic.textContent = data.document
      ? "PDF Summary — " + data.document
      : "PDF Summary";

    const points = data.points || [];
    if (points.length) {
      const items = points.map(function (p) {
        const page = p.page !== undefined ? ' <span class="summary-page">(page ' + p.page + ")</span>" : "";
        return (
          "<li><strong>" + escapeHtml(p.text || "") + "</strong>" + page + "</li>"
        );
      }).join("");
      summarySummary.innerHTML =
        "<ul class=\"summary-list\">" + items + "</ul>";
    } else {
      summarySummary.textContent = data.summary || "No summary generated.";
    }

    summaryResult.classList.remove("hidden");
    input.scrollIntoView({ behavior: "smooth", block: "nearest" });

    lastSummary = {
      document: data.document || "uploaded PDF",
      summary: data.summary || "",
      points: data.points || [],
    };
    downloadButton.disabled = false;
    downloadButton.style.display = "inline-block";
  }

  function escapeHtml(text) {
    if (!text) return "";
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
  }

  async function clearPdf() {
    showLoader(true, "Clearing PDF data...");
    try {
      const response = await fetch("/api/clear-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });

      let data;
      try {
        data = await response.json();
      } catch (parseErr) {
        throw new Error("Server returned an invalid response.");
      }

      showLoader(false);

      if (!response.ok) {
        if (data && data.error) {
          setError(data.error);
        } else {
          setError("Server error (status " + response.status + ").");
        }
        return;
      }

      // Reset all PDF-related state.
      uploadedPdf = null;
      lastSummary = null;

      // Clear summary results.
      hideSummaryResults();
       // Clear search results.
       hideSearchResults();
       // Clear analytics results.
       analyticsResult.style.display = "none";
       analyticsResult.textContent = "";
       // Clear quiz results.
       quizResult.style.display = "none";
       quizResult.textContent = "";
      // Clear search input.
      searchInput.value = "";

       // Disable PDF-dependent buttons.
       summarizeButton.disabled = true;
       analyticsButton.disabled = true;
       quizButton.disabled = true;
       searchButton.disabled = true;
      clearButton.disabled = true;
      downloadButton.style.display = "none";

      // Reset PDF status text.
      pdfStatus.textContent = "No PDF uploaded.";
      pdfStatus.style.color = "var(--text-muted)";

      // Reset source to knowledge base.
      setSource("knowledge");
      sourcePdf.disabled = true;

      clearError();
    } catch (err) {
      showLoader(false);
      setError(
        isNetworkError(err)
          ? "Unable to reach the server. Make sure Flask is running."
          : err.message || "Clear failed."
      );
      console.error("[Skill Path AI] Clear error:", err);
    }
  }

  async function searchPdf(query) {
    hideSearchResults();
    searchError.style.display = "none";
    searchError.textContent = "";
    showLoader(true, "Searching the uploaded document...");

    try {
      const response = await fetch("/api/search-pdf", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: query }),
      });

      let data;
      try {
        data = await response.json();
      } catch (parseErr) {
        throw new Error("Server returned an invalid response.");
      }

      showLoader(false);

      if (!response.ok) {
        if (data && data.error) {
          searchError.textContent = data.error;
        } else {
          searchError.textContent = "Server error (status " + response.status + ").";
        }
        searchError.style.display = "block";
        return;
      }

      renderSearchResults(data);
    } catch (err) {
      showLoader(false);
      searchError.textContent =
        isNetworkError(err)
          ? "Unable to reach the server. Make sure Flask is running."
          : err.message || "Search failed.";
      searchError.style.display = "block";
      console.error("[Skill Path AI] Search error:", err);
    }
  }

  function hideSearchResults() {
    searchResults.classList.add("hidden");
    searchError.classList.add("hidden");
    searchError.textContent = "";
    searchResultsList.innerHTML = "";
    searchCountPill.textContent = "Results: —";
  }

  function renderSearchResults(data) {
    hideSearchResults();

    if (data.error) {
      searchError.textContent = data.error || "Unable to search the PDF.";
      searchError.style.display = "block";
      return;
    }

    const matches = data.matches || [];
    const count = data.count !== undefined ? data.count : 0;
    searchCountPill.textContent = "Results: " + count;
    searchResultsTopic.textContent = data.document
      ? "Search Results — " + data.document
      : "Search Results";

    if (matches.length === 0) {
      searchError.textContent = "No results found for \"" + escapeHtml(data.query || "") + "\".";
      searchError.style.display = "block";
      return;
    }

    const items = matches.map(function (m) {
      var page = m.page !== undefined ? " (page " + m.page + ")" : "";
      return (
        "<div class=\"search-result-item\">" +
        "<strong>" + escapeHtml(m.snippet || "") + "</strong>" +
        "<span>" + page + "</span>" +
        "</div>"
      );
    }).join("");
    searchResultsList.innerHTML = items;

    searchResults.classList.remove("hidden");
    input.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  async function handleSubmit(event) {
    event.preventDefault();

    const question = (input.value || "").trim();
    if (!question) {
      setError("Please type a question before asking.");
      input.focus();
      return;
    }

    if (question.length > MAX_LENGTH) {
      setError("Question is too long. Please shorten it.");
      input.focus();
      return;
    }

    clearError();
    hideResults();
    showLoader(
      true,
      currentSource === "pdf" ? "Searching the uploaded document..." : "Finding the most relevant note..."
    );

    const endpoint = currentSource === "pdf" ? "/api/ask-pdf" : "/api/ask";

    console.log("[Skill Path AI] Submitting question:", question, "via", endpoint);

    try {
      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question: question }),
      });

      console.log("[Skill Path AI] Response status:", response.status);

      let data;
      try {
        data = await response.json();
      } catch (parseErr) {
        setError("Server returned an invalid response. Please try again.");
        console.error("[Skill Path AI] Failed to parse JSON response:", parseErr);
        showLoader(false);
        return;
      }

      if (!response.ok) {
        if (data && data.error) {
          setError(data.error);
        } else {
          setError("Server error (status " + response.status + ").");
        }
        console.error("[Skill Path AI] API error:", response.status, data);
        showLoader(false);
        return;
      }

      console.log("[Skill Path AI] API response:", data);
      renderResult(data);
    } catch (err) {
      setError("Unable to reach the server. Make sure Flask is running.");
      console.error("[Skill Path AI] Network error:", err);
      showLoader(false);
    }
  }

  form.addEventListener("submit", handleSubmit);

  // Allow Enter to submit when the input is focused (single-line input).
  input.addEventListener("keydown", function (event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event("submit"));
    }
  });
})();
