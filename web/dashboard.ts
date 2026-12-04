import { createApp, onMounted, onUnmounted, reactive, ref } from "vue";

const format = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const labels = { running: "Выполняется", done: "Завершено", failed: "Ошибка" };
const workers = ["CPU-1", "CPU-2"] as const;

// Поля ответа FastAPI, которые панель показывает во время и после расчёта.
interface JobSnapshot {
  job_id: string;
  status: keyof typeof labels;
  total_blocks: number;
  processed_blocks: number;
  counts: Record<(typeof workers)[number], number>;
  elapsed_ms: number;
  cpu_time_ms: number;
  cpu_percent: number | null;
  rss_mib: number | null;
  peak_rss_mib: number | null;
  result_preview: number[] | null;
  verified: boolean | null;
  error: string | null;
}

interface CpuSample {
  time: number;
  cpu: number;
}

function formatMetric(value: number | null | undefined, unit: string) {
  return value == null ? "—" : `${format.format(value)} ${unit}`;
}

async function requestJob(url: string, options?: RequestInit): Promise<JobSnapshot> {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "Проверь параметры расчёта.");
  }
  return response.json();
}

createApp({
  setup() {
    // Vue обновляет форму, счётчики и метрики при изменении этих значений.
    const params = reactive({ size: 3_000_000, chunk_size: 5_000, repeats: 200 });
    const job = ref<JobSnapshot | null>(null);
    const error = ref("");
    const busy = ref(false);
    const chart = ref<HTMLCanvasElement | null>(null);
    const chartScale = ref("");
    const samples: CpuSample[] = [];

    function drawChart() {
      const canvas = chart.value;
      if (!canvas) return;
      const { width, height } = canvas.getBoundingClientRect();
      // Подстраиваем разрешение canvas под плотность пикселей экрана.
      const scale = window.devicePixelRatio || 1;
      canvas.width = Math.round(width * scale);
      canvas.height = Math.round(height * scale);
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      ctx.scale(scale, scale);
      ctx.fillStyle = "#f0f5f7";
      ctx.fillRect(0, 0, width, height);
      const peak = Math.max(0, ...samples.map((sample) => sample.cpu));
      // У процесса может быть больше 100% CPU, если он занимает несколько ядер.
      const ceiling = Math.max(100, Math.ceil(peak / 100) * 100);
      const lastSample = samples.at(-1);
      chartScale.value = lastSample ? `0–${ceiling}%` : "";
      if (!lastSample) return;

      const windowEnd = lastSample.time;
      const windowStart = Math.max(0, windowEnd - 15000);
      const duration = Math.max(1000, windowEnd - windowStart);
      ctx.beginPath();
      for (const [index, sample] of samples.entries()) {
        const x = 4 + (width - 8) * (sample.time - windowStart) / duration;
        const y = height - 4 - (height - 8) * sample.cpu / ceiling;
        if (samples.length === 1) ctx.arc(x, y, 2, 0, 2 * Math.PI);
        else if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#006955";
      ctx.stroke();
    }

    function showJob(snapshot: JobSnapshot) {
      job.value = snapshot;
      // Сервер иногда возвращает тот же замер. Сохраняем только новые точки за 15 секунд.
      if (snapshot.cpu_percent != null && samples.at(-1)?.time !== snapshot.elapsed_ms) {
        samples.push({ time: snapshot.elapsed_ms, cpu: snapshot.cpu_percent });
        while (samples[0].time < snapshot.elapsed_ms - 15000) samples.shift();
        drawChart();
      }
    }

    async function startJob() {
      if (busy.value) return;
      error.value = "";
      busy.value = true;
      try {
        const submitted = await requestJob("/jobs", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(params)
        });
        samples.length = 0;
        drawChart();
        showJob(submitted);
        // Запрашиваем состояние по идентификатору, пока расчёт выполняется.
        // Следующий опрос начинается после ответа на предыдущий.
        let current = submitted;
        while (current.status === "running") {
          await new Promise((resolve) => setTimeout(resolve, 250));
          current = await requestJob(`/jobs/${submitted.job_id}`);
          showJob(current);
        }
        if (current.error) throw new Error(current.error);
      } catch (failure) {
        error.value = failure instanceof Error ? failure.message : "Ошибка запроса.";
      } finally {
        busy.value = false;
      }
    }

    const resizeObserver = new ResizeObserver(drawChart);
    onMounted(() => {
      if (chart.value) resizeObserver.observe(chart.value);
    });
    onUnmounted(() => resizeObserver.disconnect());

    return { params, job, error, busy, chart, chartScale, format, labels, workers, formatMetric, startJob };
  }
}).mount("#dashboard");
