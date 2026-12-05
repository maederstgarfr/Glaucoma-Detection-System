
import { useEffect, useRef, useState } from 'react'
import './App.css'

// آدرس API بک‌اند
// در اجرای محلی، بک‌اند باید روی پورت 8000 اجرا شود.
const API_BASE = import.meta.env.VITE_API_BASE_URL || ''

// صفحات منوی اصلی
const menuItems = [
  { id: 'dashboard', icon: '▦', label: 'داشبورد' },
  { id: 'analysis', icon: '◎', label: 'تحلیل تصویر' },
  { id: 'comparison', icon: '▥', label: 'مقایسه مدل‌ها' },
  { id: 'explainable', icon: '◉', label: 'Explainable AI' },
  { id: 'about', icon: 'ⓘ', label: 'درباره پروژه' },
]

// معیارهای ارزیابی
const metrics = [
  { label: 'Accuracy', fa: 'دقت کلی' },
  { label: 'Precision', fa: 'دقت پیش‌بینی مثبت' },
  { label: 'Sensitivity', fa: 'حساسیت' },
  { label: 'Specificity', fa: 'ویژگی' },
  { label: 'F1-score', fa: 'میانگین هارمونیک' },
  { label: 'AUC-ROC', fa: 'مساحت زیر منحنی' },
]

function App() {
  // ----------------------------------------------------------
  // وضعیت صفحات و تصویر
  // ----------------------------------------------------------

  const [activePage, setActivePage] = useState('dashboard')
  const [selectedFile, setSelectedFile] = useState(null)
  const [preview, setPreview] = useState('')
  const [notice, setNotice] = useState('')
  const [result, setResult] = useState(null)

  // وضعیت اتصال سرور
  const [serverStatus, setServerStatus] = useState('checking')

  // وضعیت اجرای تحلیل
  const [loading, setLoading] = useState(false)

  const fileInput = useRef(null)

  const pageTitle =
    menuItems.find((item) => item.id === activePage)?.label || 'داشبورد'

  // ----------------------------------------------------------
  // بررسی اتصال بک‌اند هنگام باز شدن برنامه
  // ----------------------------------------------------------

  useEffect(() => {
    let isMounted = true

    async function checkServer() {
      try {
        const response = await fetch(`${API_BASE}/api/status`)
        
        if (!response.ok) {
          throw new Error('Server response was not successful')
        }

        const data = await response.json()

        if (isMounted) {
          setServerStatus(
            data.status === 'ok' ? 'connected' : 'error'
          )
        }
      } catch {
        if (isMounted) {
          setServerStatus('disconnected')
        }
      }
    }

    checkServer()

    return () => {
      isMounted = false
    }
  }, [])

  // ----------------------------------------------------------
  // انتخاب و بارگذاری تصویر
  // ----------------------------------------------------------

  function chooseFile(event) {
    const file = event.target.files?.[0]

    // امکان انتخاب دوباره همان فایل
    event.target.value = ''

    if (!file) return

    const allowedTypes = [
      'image/jpeg',
      'image/png',
      'image/webp',
    ]

    if (!allowedTypes.includes(file.type)) {
      setNotice('فقط تصاویر JPG، PNG و WEBP قابل قبول هستند.')
      return
    }

    if (file.size > 10 * 1024 * 1024) {
      setNotice('حجم تصویر نباید بیشتر از ۱۰ مگابایت باشد.')
      return
    }

    const reader = new FileReader()

    reader.onload = () => {
      setPreview(reader.result)
      setSelectedFile(file)
      setResult(null)
      setNotice('تصویر با موفقیت بارگذاری شد و آماده تحلیل است.')
    }

    reader.onerror = () => {
      setNotice('خواندن تصویر ناموفق بود. دوباره تلاش کن.')
    }

    reader.readAsDataURL(file)
  }

  // ----------------------------------------------------------
  // حذف تصویر
  // ----------------------------------------------------------

  function removeImage() {
    setSelectedFile(null)
    setPreview('')
    setResult(null)
    setNotice('تصویر حذف شد.')
  }

  // ----------------------------------------------------------
  // ارسال تصویر به بک‌اند و دریافت نتیجه واقعی
  // ----------------------------------------------------------

  async function startAnalysis() {
    if (!selectedFile) {
      setNotice('ابتدا یک تصویر انتخاب کن.')
      return
    }

    if (serverStatus !== 'connected') {
      setNotice(
        'ارتباط با سرور برقرار نیست. ابتدا بک‌اند را اجرا کن.'
      )
      return
    }

    setLoading(true)
    setResult(null)
    setNotice('تصویر در حال ارسال و تحلیل توسط مدل است...')

    try {
      // ساخت درخواست ارسال فایل
      const formData = new FormData()
      formData.append('file', selectedFile)

      // ارسال درخواست به API
      const response = await fetch(`${API_BASE}/api/predict`, {
        method: 'POST',
        body: formData,
      })

      // دریافت پاسخ سرور
      const data = await response.json()

      if (!response.ok) {
        throw new Error(
          data.detail || 'خطا در اجرای مدل'
        )
      }

      if (!data.success) {
        throw new Error('پیش‌بینی با موفقیت انجام نشد.')
      }

      // ذخیره نتایج برای نمایش در رابط
      setResult(data)

      setNotice('تحلیل تصویر با موفقیت انجام شد.')

    } catch (error) {
      setNotice(
        `خطا در تحلیل تصویر: ${error.message}`
      )
    } finally {
      setLoading(false)
    }
  }

  // ----------------------------------------------------------
  // جابه‌جایی میان صفحات
  // ----------------------------------------------------------

  function navigate(page) {
    setActivePage(page)
    setNotice('')
    window.scrollTo({ top: 0, behavior: 'smooth' })
  }

  // ----------------------------------------------------------
  // نمایش وضعیت سرور
  // ----------------------------------------------------------

  function getServerText() {
    if (serverStatus === 'checking') return 'در حال بررسی اتصال سرور'
    if (serverStatus === 'connected') return 'مدل EfficientNet-B0 متصل است'
    return 'ارتباط با سرور برقرار نیست'
  }

  // ----------------------------------------------------------
  // صفحه داشبورد
  // ----------------------------------------------------------

  function renderDashboard() {
    return (
      <>
        <div className="status-banner">
          <span className="status-dot" />
          {getServerText()}.
          خروجی‌ها صرفاً برای اهداف پژوهشی هستند و تشخیص پزشکی محسوب نمی‌شوند.
        </div>

        <section className="hero">
          <div className="hero-art">
            <div className="orbit orbit-one" />
            <div className="orbit orbit-two" />
            <div className="ai-circle">AI</div>
            <span className="sparkle sparkle-one">✦</span>
            <span className="sparkle sparkle-two">✧</span>
          </div>

          <div className="hero-content">
            <span className="eyebrow">DEEP LEARNING · XAI</span>
            <h2>ارزیابی هوشمند تصاویر شبکیه</h2>
            <p>
              طبقه‌بندی تصاویر فوندوس برای بررسی احتمال گلوکوم
              با استفاده از مدل آموزش‌دیده EfficientNet-B0
            </p>
            <button
              className="primary-button"
              onClick={() => navigate('analysis')}
            >
              شروع تحلیل تصویر <span>←</span>
            </button>
          </div>
        </section>

        <section className="section">
          <div className="section-heading">
            <div>
              <h3>نمای کلی پروژه</h3>
              <p>وضعیت فعلی محیط پژوهشی</p>
            </div>
            <span className="muted-label">نسخه پژوهشی</span>
          </div>

          <div className="overview-grid">
            <div className="overview-card">
              <span className="card-icon purple">▧</span>
              <span className="card-label">مدل فعال</span>
              <strong>EfficientNet-B0</strong>
              <small>مجموعه پنج مدل آموزش‌دیده</small>
            </div>

            <div className="overview-card">
              <span className="card-icon cyan">◎</span>
              <span className="card-label">تحلیل تصاویر</span>
              <strong>فعال</strong>
              <small>پیش‌بینی از طریق API</small>
            </div>

            <div className="overview-card">
              <span className="card-icon orange">▤</span>
              <span className="card-label">تعداد کلاس‌ها</span>
              <strong>۲ کلاس</strong>
              <small>سالم و گلوکوم</small>
            </div>

            <div className="overview-card">
              <span className="card-icon blue">◉</span>
              <span className="card-label">توضیح‌پذیری</span>
              <strong>Grad-CAM</strong>
              <small>فعال و پیاده‌سازی‌شده</small>
            </div>
          </div>
        </section>

        <section className="section">
          <div className="section-heading">
            <div>
              <h3>مقایسه عملکرد مدل‌ها</h3>
              <p>
                نتایج ارزیابی در صفحه مقایسه مدل‌ها قابل مشاهده است.
              </p>
            </div>

            <button
              className="text-button"
              onClick={() => navigate('comparison')}
            >
              مشاهده جدول ←
            </button>
          </div>

          <div className="metric-grid">
            {metrics.slice(0, 4).map((metric) => (
              <div className="metric-card" key={metric.label}>
                <span>{metric.label}</span>
                <strong>—</strong>
                <small>{metric.fa}</small>
              </div>
            ))}
          </div>
        </section>
      </>
    )
  }

  // ----------------------------------------------------------
  // نمایش نتیجه پیش‌بینی
  // ----------------------------------------------------------

  function renderPredictionResult() {
    if (!result) return null

    const healthy = result.probabilities_percent.healthy
    const glaucoma = result.probabilities_percent.glaucoma

    const isGlaucoma = result.predicted_class === 1

    return (
      <section className="panel prediction-result">
        <div className="section-heading">
          <div>
            <h3>نتیجه تحلیل تصویر</h3>
            <p>خروجی واقعی مدل EfficientNet-B0</p>
          </div>
          <span className="badge">تحلیل انجام شد</span>
        </div>

        <div className="overview-grid">
          <div className="overview-card">
            <span className="card-label">نتیجه طبقه‌بندی</span>
            <strong>
              {isGlaucoma ? 'گلوکوم' : 'سالم'}
            </strong>
            <small>
              {isGlaucoma
                ? 'مدل تصویر را در کلاس گلوکوم قرار داده است.'
                : 'مدل تصویر را در کلاس سالم قرار داده است.'}
            </small>
          </div>

          <div className="overview-card">
            <span className="card-label">احتمال کلاس سالم</span>
            <strong>{healthy.toFixed(2)}٪</strong>
            <small>Healthy - Class 0</small>
          </div>

          <div className="overview-card">
            <span className="card-label">احتمال کلاس گلوکوم</span>
            <strong>{glaucoma.toFixed(2)}٪</strong>
            <small>Glaucoma - Class 1</small>
          </div>

          <div className="overview-card">
            <span className="card-label">زمان تحلیل</span>
            <strong>{result.inference_time_ms} ms</strong>
            <small>زمان اجرای پیش‌بینی</small>
          </div>
        </div>

        <h3>توزیع احتمال کلاس‌ها</h3>

        <div className="probability-row">
          <div className="section-heading">
            <strong>سالم</strong>
            <strong>{healthy.toFixed(2)}٪</strong>
          </div>
          <div className="probability-track">
            <div
              className="probability-fill healthy-fill"
              style={{ width: `${healthy}%` }}
            />
          </div>
        </div>

        <div className="probability-row">
          <div className="section-heading">
            <strong>گلوکوم</strong>
            <strong>{glaucoma.toFixed(2)}٪</strong>
          </div>
          <div className="probability-track">
            <div
              className="probability-fill glaucoma-fill"
              style={{ width: `${glaucoma}%` }}
            />
          </div>
        </div>

        {/* Five-Fold Ensemble Grad-CAM */}
        <div className="gradcam-section">
          <h3>تحلیل بصری مدل با Grad-CAM</h3>

          {result.gradcam?.available ? (
            <>
              <p>
                نقشه حرارتی حاصل از ترکیب خروجی پنج مدل EfficientNet-B0
                برای نمایش نواحی مؤثر در تصمیم مدل.
              </p>

              <div className="gradcam-image-wrapper">
                <img
                  src={`data:${result.gradcam.format};base64,${result.gradcam.image_base64}`}
                  alt="Five-Fold Consensus Grad-CAM"
                  className="gradcam-image"
                />
              </div>

              <small>
                روش: {result.gradcam.method} |
                تعداد مدل‌های مشارکت‌کننده: {result.gradcam.models_used}
              </small>
            </>
          ) : (
            <p className="muted-text">
              نقشه حرارتی در دسترس نیست.
              {result.gradcam?.error
                ? ` خطا: ${result.gradcam.error}`
                : ''}
            </p>
          )}
        </div>


        <h3>خروجی مدل‌های پنج‌گانه</h3>

        <div className="table-wrapper">
          <table>
            <thead>
              <tr>
                <th>مدل</th>
                <th>احتمال سالم</th>
                <th>احتمال گلوکوم</th>
              </tr>
            </thead>
            <tbody>
              {result.fold_predictions.map((fold) => (
                <tr key={fold.fold}>
                  <td>Fold {fold.fold}</td>
                  <td>
                    {(fold.healthy_probability * 100).toFixed(2)}٪
                  </td>
                  <td>
                    {(fold.glaucoma_probability * 100).toFixed(2)}٪
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>

        <p className="muted-text">
          مدل نهایی از میانگین احتمال‌های خروجی پنج مدل تشکیل شده است.
          درصدها احتمال خروجی مدل هستند و نباید به‌عنوان اطمینان پزشکی تفسیر شوند.
        </p>

        <div className="notice">
          هشدار پژوهشی: این سامانه ابزار تشخیص پزشکی نیست و نتیجه آن
          باید صرفاً در چارچوب پژوهش بررسی شود.
        </div>
      </section>
    )
  }

  // ----------------------------------------------------------
  // صفحه تحلیل تصویر
  // ----------------------------------------------------------

  function renderAnalysis() {
    return (
      <>
        <div className="status-banner">
          تحلیل تصویر با مدل آموزش‌دیده EfficientNet-B0 انجام می‌شود.
        </div>

        <section className="panel">
          <div className="section-heading">
            <div>
              <h3>بارگذاری تصویر شبکیه</h3>
              <p>تصویر فوندوس را از رایانه انتخاب کن.</p>
            </div>
            <span className="badge">حداکثر ۱۰ مگابایت</span>
          </div>

          <input
            ref={fileInput}
            className="hidden-input"
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={chooseFile}
          />

          {!preview ? (
            <button
              className="upload-area"
              onClick={() => fileInput.current?.click()}
            >
              <span className="upload-icon">↑</span>
              <strong>برای انتخاب تصویر کلیک کن</strong>
              <span>فرمت‌های JPG، PNG و WEBP</span>
              <span className="outline-button">انتخاب فایل</span>
            </button>
          ) : (
            <div className="preview-layout">
              <div className="preview-image">
                <img
                  src={preview}
                  alt="تصویر اصلی انتخاب‌شده"
                />
              </div>

              <div className="file-details">
                <span className="card-icon cyan">▧</span>
                <h4>تصویر انتخاب شد</h4>
                <p className="filename">{selectedFile?.name}</p>
                <p>
                  حجم فایل:
                  {' '}
                  {(
                    (selectedFile?.size || 0) /
                    1024 /
                    1024
                  ).toFixed(2)}
                  {' '}مگابایت
                </p>

                <div className="button-row">
                  <button
                    className="secondary-button"
                    onClick={() => fileInput.current?.click()}
                    disabled={loading}
                  >
                    جایگزینی تصویر
                  </button>

                  <button
                    className="danger-button"
                    onClick={removeImage}
                    disabled={loading}
                  >
                    حذف تصویر
                  </button>
                </div>
              </div>
            </div>
          )}

          {notice && (
            <div className="notice" role="status">
              {notice}
            </div>
          )}

          <div className="analysis-controls">
            <label htmlFor="model-select">مدل مورد استفاده</label>

            <select id="model-select" value="EfficientNet-B0" disabled>
              <option value="EfficientNet-B0">
                EfficientNet-B0 - Five-Fold Ensemble
              </option>
            </select>

            <button
              className="primary-button"
              onClick={startAnalysis}
              disabled={loading || !selectedFile}
            >
              {loading ? 'در حال تحلیل...' : 'شروع تحلیل'}
            </button>
          </div>
        </section>

        {loading && (
          <section className="panel">
            <p>لطفاً منتظر بمان؛ پنج مدل در حال تحلیل تصویر هستند.</p>
          </section>
        )}

        {renderPredictionResult()}
      </>
    )
  }

  // ----------------------------------------------------------
  // صفحه مقایسه مدل‌ها
  // ----------------------------------------------------------

  function renderComparison() {
    return (
      <>
        <div className="status-banner">
          نتایج مدل دوم هنوز برای مقایسه نهایی آماده نشده است.
        </div>

        <section className="section">
          <div className="section-heading">
            <div>
              <h3>معیارهای ارزیابی</h3>
              <p>
                نتایج ارزیابی داخلی و خارجی مدل‌ها باید جداگانه بررسی شوند.
              </p>
            </div>
            <span className="badge">پژوهشی</span>
          </div>

          <div className="metric-grid">
            {metrics.map((metric) => (
              <div className="metric-card" key={metric.label}>
                <span>{metric.label}</span>
                <strong>—</strong>
                <small>{metric.fa}</small>
              </div>
            ))}
          </div>
        </section>

        <section className="panel">
          <h3>جدول مقایسه مدل‌ها</h3>
          <p className="muted-text">
            مدل دوم پس از بررسی معماری و اتصال وزن‌های DenseNet به این جدول
            اضافه خواهد شد.
          </p>

          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th>معیار</th>
                  <th>EfficientNet-B0</th>
                  <th>DenseNet</th>
                </tr>
              </thead>
              <tbody>
                {metrics.map((metric) => (
                  <tr key={metric.label}>
                    <td>
                      {metric.label}
                      <small>{metric.fa}</small>
                    </td>
                    <td>نتایج ارزیابی در انتظار اتصال جدول</td>
                    <td>در حال آماده‌سازی</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </>
    )
  }

  // ----------------------------------------------------------
  // صفحه هوش مصنوعی توضیح‌پذیر
  // ----------------------------------------------------------

  function renderExplainable() {
    return (
      <>
        <div className="status-banner">
          تولید نقشه حرارتی واقعی هنوز پیاده‌سازی نشده است.
        </div>

        <section className="section">
          <div className="section-heading">
            <div>
              <h3>هوش مصنوعی توضیح‌پذیر</h3>
              <p>
                بررسی نواحی مؤثر بر پیش‌بینی مدل با روش Grad-CAM
              </p>
            </div>
          </div>

          <div className="explain-grid">
            <div className="panel explain-main">
              <div className="explain-symbol">✳</div>
              <h3>Grad-CAM</h3>
              <p>
                Grad-CAM از نقشه حرارتی برای نمایش نواحی مؤثر بر پیش‌بینی
                مدل استفاده می‌کند. این نقشه به‌تنهایی دلیل قطعی پزشکی نیست.
              </p>
              <span className="badge">فعال</span>
            </div>

            <div className="panel">
              <h3>مراحل توضیح</h3>

              <div className="step-item">
                <span>01</span>
                <div>
                  <strong>انتخاب تصویر</strong>
                  <small>تصویر ورودی مدل</small>
                </div>
              </div>

              <div className="step-item">
                <span>02</span>
                <div>
                  <strong>اجرای مدل</strong>
                  <small>تولید خروجی مدل آموزش‌دیده</small>
                </div>
              </div>

              <div className="step-item">
                <span>03</span>
                <div>
                  <strong>تولید نقشه حرارتی</strong>
                  <small>نمایش توضیح روی تصویر</small>
                </div>
              </div>

              <button
                className="secondary-button full-button"
                onClick={() => navigate('analysis')}
              >
                رفتن به تحلیل تصویر
              </button>
            </div>
          </div>
        </section>
      </>
    )
  }

  // ----------------------------------------------------------
  // صفحه درباره پروژه
  // ----------------------------------------------------------

  function renderAbout() {
    return (
      <>
        <div className="status-banner">
          این نرم‌افزار یک رابط پژوهشی است و جایگزین ارزیابی چشم‌پزشک نیست.
        </div>

        <section className="panel about-panel">
          <span className="eyebrow">GLAUCOMA AI · RESEARCH PROJECT</span>

          <h2>درباره پروژه</h2>

          <p>
            هدف این پروژه طراحی سامانه‌ای مبتنی بر یادگیری عمیق
            برای طبقه‌بندی تصاویر فوندوس به دو کلاس سالم و گلوکوم است.
            در این پروژه از معماری EfficientNet-B0 استفاده شده است.
          </p>

          <h3>مدل‌های مورد بررسی</h3>

          <div className="about-models">
            <div className="overview-card">
              <strong>EfficientNet-B0</strong>
              <small>مدل فعال با مجموعه پنج‌تایی</small>
            </div>

            <div className="overview-card">
              <strong>DenseNet</strong>
              <small>در انتظار اتصال و ارزیابی</small>
            </div>
          </div>

          <h3>معیارهای ارزیابی</h3>
          <p>
            Accuracy، Precision، Sensitivity، Specificity،
            F1-score و AUC-ROC
          </p>

          <h3>داده‌های پژوهش</h3>
          <p>
            آموزش با ACRIMA و PAPILA و ارزیابی خارجی با G1020 و ORIGA.
          </p>

          <h3>وضعیت فعلی</h3>
          <p>
            اتصال مدل EfficientNet-B0 به رابط کاربری فعال شده است.
            پیاده‌سازی Grad-CAM و اتصال مدل دوم در مراحل بعد انجام می‌شود.
          </p>
        </section>
      </>
    )
  }

  // ----------------------------------------------------------
  // تعیین محتوای صفحه فعال
  // ----------------------------------------------------------

  const pageContent = {
    dashboard: renderDashboard,
    analysis: renderAnalysis,
    comparison: renderComparison,
    explainable: renderExplainable,
    about: renderAbout,
  }

  // ----------------------------------------------------------
  // ساختار اصلی رابط کاربری
  // ----------------------------------------------------------

  return (
    <div className="app-shell" dir="rtl">

      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">G</div>
          <div>
            <strong>Glaucoma<span>AI</span></strong>
            <small>Medical Research Platform</small>
          </div>
        </div>

        <div className="menu-label">منوی اصلی</div>

        <nav className="navigation" aria-label="منوی اصلی">
          {menuItems.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${
                activePage === item.id ? 'active' : ''
              }`}
              onClick={() => navigate(item.id)}
              aria-current={
                activePage === item.id ? 'page' : undefined
              }
            >
              <span className="nav-icon">{item.icon}</span>
              <span>{item.label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-status">
          <span className="status-dot" />
          <div>
            <strong>وضعیت سرور</strong>
            <small>{getServerText()}</small>
          </div>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div>
            <span className="eyebrow">
              AI-POWERED MEDICAL RESEARCH
            </span>
            <h1>{pageTitle}</h1>
          </div>

          <div className="project-chip">
            <span>AI</span>
            <div>
              <strong>پروژه تحقیقاتی</strong>
              <small>Glaucoma Detection</small>
            </div>
          </div>
        </header>

        {pageContent[activePage]()}

        <footer>
          Glaucoma AI Research Interface · Prototype v2.0
        </footer>
      </main>
    </div>
  )
}

export default App
