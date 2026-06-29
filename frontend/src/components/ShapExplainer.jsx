import { useRef, useState, useEffect } from 'react'
import Chart from 'chart.js/auto'

export default function ShapExplainer() {
  const chartRef = useRef(null)
  const canvasRef = useRef(null)
  const [error, setError] = useState('')

  // Cleanup
  useEffect(() => {
    return () => { if (chartRef.current) chartRef.current.destroy() }
  }, [])

  async function handleExplain() {
    const index = parseInt(document.getElementById('shapIndex').value) || 100
    setError('')

    try {
      const res = await fetch(`/api/shap?index=${index}`)
      const data = await res.json()

      if (data.error) { setError(data.error); return }

      const labels = data.map(d => d.feature)
      const values = data.map(d => (d.shap * 100).toFixed(2))
      const colors = values.map(v =>
        v > 10 ? 'rgba(220,38,38,.55)' :
        v > 5  ? 'rgba(217,119,6,.55)' :
                 'rgba(55,65,81,.45)'
      )

      const ctx = canvasRef.current?.getContext('2d')
      if (!ctx) return
      if (chartRef.current) chartRef.current.destroy()

      chartRef.current = new Chart(ctx, {
        type: 'bar',
        data: {
          labels,
          datasets: [{
            label: 'SHAP Contribution (%)',
            data: values,
            backgroundColor: colors,
            borderRadius: 4,
          }],
        },
        options: {
          indexAxis: 'y',
          responsive: true,
          plugins: {
            legend: { display: false },
            tooltip: { callbacks: { label: ctx => ` ${ctx.parsed.x}%` } },
          },
          scales: {
            x: { grid: { color: '#f3f4f6' }, ticks: { callback: v => v + '%', color: '#9ca3af' } },
            y: { grid: { display: false }, ticks: { color: '#6b7280', font: { size: 11 } } },
          },
        },
      })
    } catch (err) {
      setError('SHAP computation error: ' + err.message)
    }
  }

  return (
    <section className="card" id="sec-shap">
      <h2 className="section-title">🔍 Step 3 — Why is it Anomalous? (SHAP)</h2>
      <p className="section-desc">
        SHAP shows which sensors contributed most to the anomaly score at the selected time-step.
        Higher bar = that sensor is more responsible.
      </p>

      <div className="shap-controls">
        <label htmlFor="shapIndex">Select Time Index:</label>
        <input id="shapIndex" type="number" min="0" defaultValue={100} style={{ width: '90px' }} />
        <button className="btn-secondary" onClick={handleExplain}>Explain This Point</button>
      </div>

      <div className="chart-wrap">
        <canvas ref={canvasRef} height="120" />
      </div>

      {error && <div className="error-box">⚠ {error}</div>}
    </section>
  )
}
