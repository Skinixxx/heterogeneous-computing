import { computed, createApp, onMounted, onUnmounted, reactive, ref, watch } from "vue";
import {
  ElAlert, ElButton, ElDialog, ElEmpty, ElInput, ElMessageBox, ElOption, ElProgress, ElRadioButton,
  ElRadioGroup, ElSelect, ElTabPane, ElTabs, ElTable, ElTableColumn, ElTag
} from "element-plus";
import "element-plus/dist/index.css";

const format = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const labels = { queued: "В очереди", running: "Выполняется", done: "Завершено", failed: "Ошибка" };
const statusTypes = { queued: "warning", running: "primary", done: "success", failed: "danger" } as const;
const modeLabels = {
  auto: "Авто", cpu: "Только CPU", gpu: "Только GPU", fpga: "FPGA · симуляция", distributed: "Удалённые машины"
};
type Mode = "auto" | "cpu" | "gpu" | "fpga" | "distributed";

interface JobParameters {
  size: number;
  chunk_size: number;
  repeats: number;
  mode: Mode;
  user_id: string;
  operation: "add" | "matmul";
}

// Поля ответа FastAPI, которые панель показывает во время и после расчёта.
interface JobSnapshot {
  job_id: string;
  status: keyof typeof labels;
  queue_position: number | null;
  total_blocks: number;
  processed_blocks: number;
  counts: Record<string, number>;
  worker_labels: Record<string, string>;
  elapsed_ms: number;
  cpu_time_ms: number;
  cpu_percent: number | null;
  rss_mib: number | null;
  peak_rss_mib: number | null;
  result_preview: number[] | null;
  verified: boolean | null;
  error: string | null;
  owner_name: string;
  parameters: JobParameters;
  preparation_ms: number;
  compute_ms: number;
  verification_ms: number;
}

interface UserProfile {
  id: string;
  name: string;
  jobs: number;
  active_jobs: number;
  login: string | null;
  role: "admin" | "user";
}

interface BrowserSession {
  role: "admin" | "user" | "guest";
  user_id: string | null;
  name: string | null;
  can_logout: boolean;
  login: string | null;
  setup_required: boolean;
  setup_key_required: boolean;
}

interface Invitation {
  id: string;
  created: number;
  expires: number;
  status: "pending" | "used" | "revoked" | "expired";
  used_by: string | null;
}

interface InviteLink {
  url: string;
  expires_in: number;
}

interface QueueCounts {
  running: number;
  queued: number;
  users: number;
}

interface CpuSample {
  time: number;
  cpu: number;
}

interface Devices {
  gpu: string | null;
  gpu_reason: string | null;
  fpga_simulator: string | null;
}

interface Machine {
  id: string;
  nickname: string;
  ip: string | null;
  os: string | null;
  backend: "local" | "cpu" | "gpu" | null;
  gpu: string | null;
  online: boolean;
  cpu_percent: number | null;
  ram_percent: number | null;
  last_seen_seconds: number | null;
}

interface MachinesSnapshot {
  machines: Machine[];
  agents_enabled: boolean;
}

function formatMetric(value: number | null | undefined, unit: string) {
  return value == null ? "—" : `${format.format(value)} ${unit}`;
}

async function request<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, { cache: "no-store", ...options });
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    const field = Array.isArray(body?.detail) ? body.detail[0]?.loc?.at(-1) : null;
    const messages: Record<string, string> = {
      login: "Логин: от 3 до 32 символов, латинские буквы и цифры, точка, дефис или подчёркивание.",
      password: "Пароль должен содержать от 10 до 128 символов.",
      name: "Укажи имя от 1 до 48 символов."
    };
    throw new Error(typeof body?.detail === "string" ? body.detail : messages[field] ?? "Проверь поля формы.");
  }
  return response.status === 204 ? undefined as T : response.json();
}

function jsonOptions(method: string, value: unknown): RequestInit {
  return { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(value) };
}

const dashboard = createApp({
  setup() {
    // Vue обновляет форму, счётчики и метрики при изменении этих значений.
    const defaults: JobParameters = {
      size: 3_000_000, chunk_size: 5_000, repeats: 200, mode: "auto", user_id: "local", operation: "add"
    };
    const params = reactive({ ...defaults });
    const job = ref<JobSnapshot | null>(null);
    const jobs = ref<JobSnapshot[]>([]);
    const users = ref<UserProfile[]>([]);
    const jobFilter = ref("");
    const editingJob = ref<string | null>(null);
    const comparisonIds = ref<string[]>([]);
    const comparisonRows = computed(() => comparisonIds.value
      .map((id) => jobs.value.find((row) => row.job_id === id)).filter((row): row is JobSnapshot => !!row));
    const baseline = computed(() => comparisonRows.value.find((row) => row.parameters.mode === "cpu"));

    function speedup(row: JobSnapshot) {
      if (row.status !== "done" || !row.verified || baseline.value?.status !== "done"
          || !baseline.value.verified || !row.compute_ms) return "—";
      return format.format(baseline.value.compute_ms / row.compute_ms) + "×";
    }
    const visibleJobs = computed(() => jobs.value.filter((row) =>
      !jobFilter.value || row.parameters.user_id === jobFilter.value
    ));
    const queueCounts = ref<QueueCounts>({ running: 0, queued: 0, users: 0 });
    const session = ref<BrowserSession | null>(null);
    const isAdmin = computed(() => session.value?.role === "admin");
    const inviteToken = new URLSearchParams(window.location.hash.slice(1)).get("invite");
    const authMode = ref(inviteToken ? "register" : "login");
    const auth = reactive({ name: "", login: "", password: "", confirmation: "", token: "", invitation: "" });
    const isSetup = computed(() => !!session.value?.setup_required);
    const isRegistration = computed(() => isSetup.value || authMode.value === "register");
    const invitations = ref<Invitation[]>([]);
    const invitationLabels = { pending: "Ожидает", used: "Использован", revoked: "Отозван", expired: "Истёк" };
    const personalJobs = ref<JobSnapshot[]>([]);
    const accountError = ref("");
    const authError = ref("");
    const authBusy = ref(false);
    const inviteOpen = ref(false);
    const invite = ref<InviteLink | null>(null);
    const inviteBusy = ref(false);
    const copyNotice = ref("");
    const devices = ref<Devices | null>(null);
    const deviceStatus = ref("Проверяем GPU…");
    const workers = computed(() => job.value ? Object.keys(job.value.counts) : ["CPU-1", "CPU-2"]);
    const error = ref("");
    const busy = ref(false);
    const chart = ref<HTMLCanvasElement | null>(null);
    const chartScale = ref("");
    const samples: CpuSample[] = [];
    const activeTab = ref("jobs");
    const machineFilter = ref("all");
    const machineState = ref<MachinesSnapshot | null>(null);
    const machinesError = ref("");
    const usersError = ref("");
    const entityOpen = ref(false);
    const entity = reactive({ resource: "users" as "users" | "machines", key: "", name: "", uuid: "" });
    const entityError = ref("");
    const entityBusy = ref(false);
    const entityTitle = computed(() => entity.resource === "users"
      ? (entity.key ? "Переименовать пользователя" : "Добавить пользователя")
      : (entity.key ? "Переименовать машину" : "Добавить машину"));
    const machines = computed(() => machineState.value?.machines ?? []);
    const onlineCount = computed(() => machines.value.filter((machine) => machine.online).length);
    const hasRemote = computed(() => machines.value.some((machine) => machine.id !== "local" && machine.online));
    const visibleMachines = computed(() => machines.value.filter((machine) =>
      machineFilter.value === "all" || machine.online === (machineFilter.value === "online")
    ));
    let catalogueTimer: number | undefined;
    let jobTimer: number | undefined;
    let readingJobs = false;

    watch(() => params.mode, (mode) => {
      if (editingJob.value) return;
      if (mode === "fpga") Object.assign(params, { size: 1024, chunk_size: 256, repeats: 1 });
      if (mode === "distributed") Object.assign(params, { size: 100_000, chunk_size: 5_000, repeats: 1 });
    });
    watch(() => params.operation, (operation) => {
      if (editingJob.value) return;
      if (operation === "matmul") {
        Object.assign(params, { size: 256, chunk_size: 32, repeats: 1 });
        if (params.mode === "fpga" || params.mode === "distributed") params.mode = "auto";
      } else {
        Object.assign(params, { size: defaults.size, chunk_size: defaults.chunk_size, repeats: defaults.repeats });
      }
    });

    async function refreshMachines() {
      try {
        machineState.value = await request<MachinesSnapshot>("/machines");
        machinesError.value = "";
      } catch {
        machinesError.value = "Связь с сервером потеряна. Показаны последние полученные данные.";
      }
    }

    async function refreshUsers() {
      try {
        users.value = await request<UserProfile[]>("/users");
        usersError.value = "";
        if (!users.value.some((user) => user.id === params.user_id)) {
          params.user_id = session.value?.user_id ?? "local";
        }
        if (jobFilter.value && !users.value.some((user) => user.id === jobFilter.value)) jobFilter.value = "";
      } catch {
        usersError.value = "Не удалось обновить список пользователей.";
      }
    }

    async function refreshJobs() {
      if (readingJobs) return;
      readingJobs = true;
      try {
        const [rows, counts] = await Promise.all([
          request<JobSnapshot[]>("/jobs"), request<QueueCounts>("/queue")
        ]);
        jobs.value = rows;
        queueCounts.value = counts;
        if (job.value) {
          const current = jobs.value.find((row) => row.job_id === job.value?.job_id);
          if (current) showJob(current);
          else job.value = null;
        }
      } catch {
        // Сохраняем последнюю загруженную очередь до восстановления связи.
      } finally {
        readingJobs = false;
      }
    }

    async function signIn() {
      if (authBusy.value) return;
      authError.value = "";
      if (isRegistration.value && auth.password !== auth.confirmation) {
        authError.value = "Пароли не совпадают.";
        return;
      }
      authBusy.value = true;
      try {
        let token = inviteToken ?? auth.invitation.trim();
        if (!isSetup.value && isRegistration.value && token.includes("#")) {
          token = new URLSearchParams(token.split("#", 2)[1]).get("invite") ?? "";
        }
        if (!isSetup.value && isRegistration.value && !token) {
          authError.value = "Укажи ссылку-приглашение от администратора.";
          return;
        }
        const path = isSetup.value ? "/session/setup" : isRegistration.value ? "/invites/claim" : "/session/login";
        await request<BrowserSession>(path, jsonOptions("POST", {
          login: auth.login.trim(), password: auth.password,
          ...(isRegistration.value ? { name: auth.name.trim(), token: isSetup.value ? auth.token : token } : {})
        }));
        window.location.replace(window.location.pathname + window.location.search);
      } catch (failure) {
        authError.value = failure instanceof Error ? failure.message : "Не удалось войти.";
        // Если другой администратор завершил настройку в соседней вкладке, показываем обычный вход.
        if (isSetup.value) {
          session.value = await request<BrowserSession>("/session").catch(() => session.value);
        }
      } finally {
        authBusy.value = false;
      }
    }

    async function logout() {
      try {
        await request<void>("/session", { method: "DELETE" });
        window.location.reload();
      } catch {
        authError.value = "Не удалось завершить сеанс.";
      }
    }

    async function issueInvite() {
      if (inviteBusy.value) return;
      inviteBusy.value = true;
      usersError.value = "";
      try {
        invite.value = await request<InviteLink>("/invites", { method: "POST" });
        copyNotice.value = "";
        inviteOpen.value = true;
        await refreshAccount();
      } catch (failure) {
        usersError.value = failure instanceof Error ? failure.message : "Не удалось создать приглашение.";
      } finally {
        inviteBusy.value = false;
      }
    }

    async function refreshAccount() {
      try {
        if (session.value?.user_id) {
          personalJobs.value = await request<JobSnapshot[]>(`/jobs?user_id=${encodeURIComponent(session.value.user_id)}`);
        }
        if (isAdmin.value) invitations.value = await request<Invitation[]>("/invites");
        accountError.value = "";
      } catch (failure) {
        accountError.value = failure instanceof Error ? failure.message : "Не удалось обновить кабинет.";
      }
    }

    async function revokeInvite(id: string) {
      try {
        await request<void>(`/invites/${id}`, { method: "DELETE" });
        await refreshAccount();
      } catch (failure) {
        accountError.value = failure instanceof Error ? failure.message : "Не удалось отозвать приглашение.";
      }
    }

    function repeatJob(row: JobSnapshot) {
      cancelJobEdit();
      Object.assign(params, row.parameters, { user_id: session.value?.user_id ?? "local" });
      activeTab.value = "jobs";
    }

    function formatDate(value: number) {
      return new Date(value * 1000).toLocaleString("ru-RU");
    }

    watch(activeTab, (tab) => { if (tab === "account") void refreshAccount(); });

    async function copyInvite() {
      if (!invite.value) return;
      try {
        await navigator.clipboard.writeText(invite.value.url);
        copyNotice.value = "Ссылка скопирована.";
      } catch {
        const input = document.getElementById("invite-url");
        if (input instanceof HTMLInputElement) {
          input.focus();
          input.select();
        }
        copyNotice.value = "Скопируй выделенную ссылку вручную.";
      }
    }

    function showUserForm(user?: UserProfile) {
      Object.assign(entity, { resource: "users", key: user?.id ?? "", name: user?.name ?? "", uuid: "" });
      entityError.value = "";
      entityOpen.value = true;
    }

    function showMachineForm(machine?: Machine) {
      Object.assign(entity, { resource: "machines", key: machine?.id ?? "", name: machine?.nickname ?? "", uuid: "" });
      entityError.value = "";
      entityOpen.value = true;
    }

    async function saveEntity() {
      if (entityBusy.value) return;
      entityError.value = "";
      if (!entity.name.trim()) {
        entityError.value = "Заполни имя.";
        return;
      }
      if (entity.resource === "machines" && !entity.key &&
          !/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(entity.uuid.trim())) {
        entityError.value = "Укажи UUID машины в формате xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx.";
        return;
      }
      entityBusy.value = true;
      try {
        const path = "/" + entity.resource + (entity.key ? "/" + entity.key : "");
        const data = entity.resource === "users" ? { name: entity.name } :
          { nickname: entity.name, ...(entity.key ? {} : { id: entity.uuid.trim() }) };
        await request(path, jsonOptions(entity.key ? "PATCH" : "POST", data));
        entityOpen.value = false;
        if (entity.resource === "users") await Promise.all([refreshUsers(), refreshJobs()]);
        else await refreshMachines();
      } catch (failure) {
        entityError.value = failure instanceof Error ? failure.message : "Ошибка запроса.";
      } finally {
        entityBusy.value = false;
      }
    }

    async function removeEntity(resource: "jobs" | "users" | "machines", id: string, prompt: string) {
      try {
        await ElMessageBox.confirm(prompt, "Подтверди удаление", {
          confirmButtonText: "Удалить", cancelButtonText: "Отмена", type: "warning"
        });
      } catch {
        return;
      }
      const notice = resource === "users" ? usersError : resource === "machines" ? machinesError : error;
      notice.value = "";
      try {
        await request<void>(`/${resource}/${id}`, { method: "DELETE" });
        if (resource === "machines") await refreshMachines();
        else {
          if (resource === "jobs" && id === editingJob.value) cancelJobEdit();
          await Promise.all([refreshUsers(), refreshJobs()]);
        }
      } catch (failure) {
        notice.value = failure instanceof Error ? failure.message : "Ошибка запроса.";
      }
    }

    function drawChart() {
      const canvas = chart.value;
      if (!canvas || canvas.clientWidth === 0) return;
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
      if (job.value?.job_id !== snapshot.job_id) {
        samples.length = 0;
        drawChart();
      }
      job.value = snapshot;
      // Сервер иногда возвращает тот же замер. Сохраняем только новые точки за 15 секунд.
      if (snapshot.cpu_percent != null && samples.at(-1)?.time !== snapshot.elapsed_ms) {
        samples.push({ time: snapshot.elapsed_ms, cpu: snapshot.cpu_percent });
        while (samples[0].time < snapshot.elapsed_ms - 15000) samples.shift();
        drawChart();
      }
    }

    function editQueuedJob(row: JobSnapshot) {
      editingJob.value = row.job_id;
      Object.assign(params, row.parameters);
      error.value = "";
    }

    function cancelJobEdit() {
      const user_id = params.user_id;
      Object.assign(params, defaults, { user_id });
      editingJob.value = null;
    }

    function useProfile(profile: UserProfile) {
      cancelJobEdit();
      params.user_id = profile.id;
      activeTab.value = "jobs";
    }

    async function startJob() {
      if (busy.value) return;
      error.value = "";
      busy.value = true;
      try {
        const id = editingJob.value;
        const submitted = await request<JobSnapshot>(id ? `/jobs/${id}` : "/jobs",
          jsonOptions(id ? "PATCH" : "POST", params));
        editingJob.value = null;
        showJob(submitted);
        await Promise.all([refreshJobs(), refreshUsers()]);
      } catch (failure) {
        error.value = failure instanceof Error ? failure.message : "Ошибка запроса.";
      } finally {
        busy.value = false;
      }
    }

    async function compareModes() {
      if (busy.value) return;
      error.value = "";
      busy.value = true;
      try {
        const rows = await request<JobSnapshot[]>("/comparisons", jsonOptions("POST", params));
        comparisonIds.value = rows.map((row) => row.job_id);
        showJob(rows[0]);
        await Promise.all([refreshJobs(), refreshUsers()]);
      } catch (failure) {
        error.value = failure instanceof Error ? failure.message : "Не удалось запустить сравнение.";
      } finally {
        busy.value = false;
      }
    }

    const resizeObserver = new ResizeObserver(drawChart);
    watch(chart, (current, previous) => {
      if (previous) resizeObserver.unobserve(previous);
      if (current) resizeObserver.observe(current);
    });
    onMounted(async () => {
      try {
        session.value = await request<BrowserSession>("/session");
      } catch {
        authError.value = "Не удалось получить состояние сеанса.";
      }
      if (!session.value || session.value.role === "guest" || inviteToken) return;
      params.user_id = session.value.user_id ?? "local";
      void refreshMachines();
      void refreshUsers();
      void refreshJobs();
      catalogueTimer = window.setInterval(() => {
        void refreshMachines(); void refreshUsers();
        if (activeTab.value === "account") void refreshAccount();
      }, 3000);
      jobTimer = window.setInterval(refreshJobs, 500);
      try {
        devices.value = await request<Devices>("/devices");
        deviceStatus.value = devices.value.gpu ?? devices.value.gpu_reason ?? "GPU недоступен.";
      } catch {
        deviceStatus.value = "Не удалось получить сведения об устройствах.";
      }
    });
    onUnmounted(() => {
      resizeObserver.disconnect();
      window.clearInterval(catalogueTimer);
      window.clearInterval(jobTimer);
    });

    return {
      params, job, devices, deviceStatus, error, busy, chart, chartScale,
      format, labels, workers, formatMetric, startJob, activeTab, machineFilter,
      machineState, machinesError, visibleMachines, machines, onlineCount, hasRemote,
      jobs, users, jobFilter, visibleJobs, queueCounts, statusTypes, modeLabels, usersError,
      editingJob, editQueuedJob, cancelJobEdit, showJob, useProfile, removeEntity,
      entityOpen, entity, entityTitle, entityError, entityBusy, showUserForm, showMachineForm, saveEntity,
      session, isAdmin, inviteToken, auth, authMode, isSetup, isRegistration, authError, authBusy, signIn, logout,
      inviteOpen, invite, inviteBusy, issueInvite, copyInvite, copyNotice,
      invitations, invitationLabels, personalJobs, accountError, refreshAccount, revokeInvite, repeatJob, formatDate,
      compareModes, comparisonRows, speedup
    };
  }
});

for (const [name, component] of Object.entries({
  ElAlert, ElButton, ElDialog, ElEmpty, ElInput, ElOption, ElProgress, ElRadioButton, ElRadioGroup,
  ElSelect, ElTabPane, ElTabs, ElTable, ElTableColumn, ElTag
})) {
  dashboard.component(name, component);
}
dashboard.mount("#dashboard");
