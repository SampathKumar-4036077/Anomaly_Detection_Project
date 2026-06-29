import { useEffect, useRef } from 'react'
import Chart from 'chart.js/auto'

export default function ModelComparison({ refreshTrigger }) {
  const canvasRef = useRef(null)
  const chartRef  = useRef(null)

  async function loadCompare() {
    try {
      const res = await fetch('/api/compare')
      if (!res.ok) return
      const data = await res.json()

      const ctx = canvasRef.current?.getContext('2d')
      if (!ctx) return
      if (chartRef.current) chartRef.current.destroy()

      chartRef.current = new Chart(ctx, {
        type: 'line',
        data: {
          labels: data.indices,
          datasets: [
            {
              label: 'Model A — Deep MLP',
              data: data.model_a,
              borderColor: '#374151',
              backgroundColor: 'rgba(55,65,81,0.03)',
              borderWidth: 1.5,
              pointRadius: 0,
              fill: false,
              tension: 0.2,
            },
            {
              label: 'Model B — Shallow MLP',
              data: data.model_b,
              borderColor: '#9ca3af',
              backgroundColor: 'rgba(156,163,175,0.03)',
              borderWidth: 1.5,
              pointRadius: 0,
              fill: false,
              tension: 0.2,
              borderDash: [6, 3],
            },
          ],
        },
        options: {
          responsive: true,
          animation: { duration: 500 },
          plugins: {
            legend: {
              display: true,
              labels: { usePointStyle: true, pointStyle: 'circle', padding: 18, color: '#6b7280', font: { size: 11 } },
            },
          },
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
    } catch (_) {}
  }

  useEffect(() => { loadCompare() }, [refreshTrigger])

  // Cleanup
  useEffect(() => {
    return () => { if (chartRef.current) chartRef.current.destroy() }
  }, [])

  return (
    <section className="card" id="sec-compare">
      <h2 className="section-title">⚖️ Step 4 — Model A vs Model B Comparison</h2>
      <p className="section-desc">
        <strong>Model A (Deep MLP)</strong> — 3 hidden layers, larger capacity. &nbsp;|&nbsp;
        <strong>Model B (Shallow MLP)</strong> — 1 hidden layer, simpler model.
        <br />Compare how each model scores the same sensor data.
      </p>

      <div className="chart-wrap">
        <canvas ref={canvasRef} height="90" />
      </div>
      <button className="btn-secondary" onClick={loadCompare} style={{ marginTop: '10px' }}>
        Refresh Comparison
      </button>
    </section>
  )
}
