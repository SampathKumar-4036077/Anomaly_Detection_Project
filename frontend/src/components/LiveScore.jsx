import { useEffect, useRef, useState, useCallback } from 'react'
import Chart from 'chart.js/auto'

export default function LiveScore({ refreshTrigger }) {
  const gaugeRef   = useRef(null)
  const trendRef   = useRef(null)
  const chartRef   = useRef(null)
  const simRef     = useRef(null)

  const [score, setScore]       = useState(NaN)
  const [badge, setBadge]       = useState({ cls: 'badge-idle', text: 'No Data' })
  const [topFeat, setTopFeat]   = useState('—')
  const [totalRows, setTotalRows] = useState('—')
  const [simRunning, setSimRunning] = useState(false)

  // ── Gauge drawing ──
  const drawGauge = useCallback((s) => {
    const canvas = gaugeRef.current
    if (!canvas) return
    const ctx = canvas.getContext('2d')
    const W = canvas.width, H = canvas.height
    ctx.clearRect(0, 0, W, H)

    const cx = W / 2, cy = H - 16, r = Math.min(W, H * 2) / 2 - 12

    // Background arc
    ctx.beginPath()
    ctx.arc(cx, cy, r, Math.PI, 0, false)
    ctx.lineWidth = 16
    ctx.strokeStyle = '#e5e7eb'
    ctx.lineCap = 'round'
    ctx.stroke()

    // Score arc
    const ratio = Math.max(0, Math.min(s, 100)) / 100
    const endAngle = Math.PI + ratio * Math.PI
    const color = s >= 70 ? '#dc2626' : s >= 40 ? '#d97706' : '#16a34a'

    ctx.beginPath()
    ctx.arc(cx, cy, r, Math.PI, endAngle, false)
    ctx.lineWidth = 16
    ctx.strokeStyle = color
    ctx.lineCap = 'round'
    ctx.stroke()

    // Zone labels
    ctx.font = '600 9px Inter'
    ctx.fillStyle = '#16a34a'
    ctx.textAlign = 'left'
    ctx.fillText('NORMAL', 8, cy + 3)

    ctx.fillStyle = '#dc2626'
    ctx.textAlign = 'right'
    ctx.fillText('CRITICAL', W - 8, cy + 3)

    setScore(s)
  }, [])

  // ── Badge update ──
  const updateBadge = useCallback((s) => {
    if (isNaN(s)) return
    if (s >= 70)      setBadge({ cls: 'badge-critical', text: '🔴 CRITICAL' })
    else if (s >= 40)  setBadge({ cls: 'badge-warning',  text: '🟡 WARNING' })
    else              setBadge({ cls: 'badge-normal',   text: '🟢 NORMAL' })
  }, [])

  // ── Build trend chart ──
  const buildTrend = useCallback((labels, scores) => {
    const ctx = trendRef.current?.getContext('2d')
    if (!ctx) return
    if (chartRef.current) chartRef.current.destroy()

    chartRef.current = new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [{
          label: 'Anomaly Score (Model A)',
          data: scores,
          borderColor: '#374151',
          backgroundColor: 'rgba(55,65,81,0.04)',
          borderWidth: 1.5,
          pointRadius: 0,
          fill: true,
          tension: 0.2,
        }],
      },
      options: {
        animation: { duration: 400 },
        responsive: true,
        plugins: { legend: { display: false } },
        scales: {
          x: { display: false },
          y: {
            min: 0, max: 100,
            grid: { color: '#f3f4f6' },
            ticks: { stepSize: 25, color: '#9ca3af', font: { size: 11 } },
          },
        },
      },
    })
  }, [])

  // ── Load results ──
  useEffect(() => {
    async function load() {
      try {
        const res = await fetch('/api/results')
        if (!res.ok) return
        const data = await res.json()
        drawGauge(data.latest_score)
        updateBadge(data.latest_score)
        setTopFeat(data.top_feature || '—')
        setTotalRows(data.total_rows || '—')
        buildTrend(data.indices, data.scores_a)
      } catch (_) {}
    }
    load()
  }, [refreshTrigger, drawGauge, updateBadge, buildTrend])

  // ── Init gauge ──
  useEffect(() => { drawGauge(0) }, [drawGauge])

  // ── Simulation (SSE) ──
  function toggleSim() {
    if (simRunning) {
      if (simRef.current) { simRef.current.close(); simRef.current = null }
      setSimRunning(false)
    } else {
      const source = new EventSource('/api/simulate')
      simRef.current = source
      setSimRunning(true)

      source.onmessage = (event) => {
        try {
          const d = JSON.parse(event.data)
          if (d.error) { source.close(); setSimRunning(false); return }
          const s = d.score_a
          drawGauge(s)
          updateBadge(s)
          setTopFeat(d.top_feature || '—')

          if (chartRef.current) {
            chartRef.current.data.labels.push(chartRef.current.data.labels.length)
            chartRef.current.data.datasets[0].data.push(s)
            if (chartRef.current.data.labels.length > 500) {
              chartRef.current.data.labels.shift()
              chartRef.current.data.datasets[0].data.shift()
            }
            chartRef.current.update('none')
          }
        } catch (_) {}
      }

      source.onerror = () => { source.close(); setSimRunning(false) }
    }
  }

  // Cleanup on unmount
  useEffect(() => {
    return () => {
      if (simRef.current) simRef.current.close()
      if (chartRef.current) chartRef.current.destroy()
    }
  }, [])

  const gaugeColor = isNaN(score) ? 'var(--text)' : score >= 70 ? '#dc2626' : score >= 40 ? '#d97706' : '#16a34a'

  return (
    <section className="card" id="sec-score">
      <h2 className="section-title">📊 Step 2 — Live Anomaly Score</h2>
      <p className="section-desc">Current anomaly reading from Model A. Score 0 = Normal · 100 = Critical.</p>

      <div className="score-row">
        <div className="gauge-wrap">
          <canvas ref={gaugeRef} width="240" height="140" />
          <div className="gauge-number" style={{ color: gaugeColor }}>
            {isNaN(score) ? '—' : Math.round(score)}
          </div>
          <div className="gauge-label">/ 100</div>
        </div>

        <div className="score-info">
          <div className="info-item">
            <span className="info-label">Status</span>
            <span className={`badge ${badge.cls}`}>{badge.text}</span>
          </div>
          <div className="info-item">
            <span className="info-label">Top Sensor</span>
            <span className="info-value">{topFeat}</span>
          </div>
          <div className="info-item">
            <span className="info-label">Total Rows Scored</span>
            <span className="info-value">{totalRows}</span>
          </div>

          <button className={`btn-sim ${simRunning ? 'active' : ''}`} onClick={toggleSim}>
            {simRunning ? '⏹ Stop Simulation' : '▶ Start Real-Time Simulation'}
          </button>
        </div>
      </div>

      <div className="chart-wrap">
        <h3 className="chart-title">Anomaly Score Trend (last 500 readings — Model A)</h3>
        <canvas ref={trendRef} height="90" />
      </div>
    </section>
  )
}
