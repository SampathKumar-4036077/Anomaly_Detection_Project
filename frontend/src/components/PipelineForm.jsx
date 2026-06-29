import { useState, useRef } from 'react'

export default function PipelineForm({ setPipelineStatus, onComplete }) {
  const [error, setError] = useState('')
  const [running, setRunning] = useState(false)
  const [progress, setProgress] = useState({ visible: false, width: '0%', label: 'Starting…' })
  const intervalRef = useRef(null)

  async function handleRun() {
    const windowSize = parseInt(document.getElementById('windowSize').value)
    const epochs     = parseInt(document.getElementById('epochs').value)
    const batchSize  = parseInt(document.getElementById('batchSize').value) || 64
    const model      = document.getElementById('modelChoice').value

    setError('')

    if (!windowSize || windowSize < 1) { setError('Please enter a valid Window Size.'); return }
    if (!epochs || epochs < 1)         { setError('Please enter a valid number of Epochs.'); return }

    setRunning(true)
    setProgress({ visible: true, width: '0%', label: 'Starting…' })

    const modelLabel = model === 'both' ? 'Both Models' : model === 'A' ? 'Model A' : 'Model B'
    setPipelineStatus({ state: 'running', text: `● Training ${modelLabel}…` })

    try {
      const res = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ window: windowSize, epochs, batch_size: batchSize, model }),
      })
      const data = await res.json()
      if (!res.ok) { setError(data.error || 'Server error.'); setRunning(false); return }

      pollStatus()
    } catch (err) {
      setError('Could not reach server: ' + err.message)
      setRunning(false)
      setPipelineStatus({ state: 'idle', text: '● Idle' })
    }
  }

  function pollStatus() {
    const steps = ['Training models…', 'Detecting anomalies…', 'Done']

    intervalRef.current = setInterval(async () => {
      try {
        const res = await fetch('/api/status')
        const data = await res.json()

        const pct = steps.indexOf(data.step)
        if (pct >= 0) {
          setProgress(p => ({ ...p, width: Math.min(90, (pct + 1) * 30) + '%', label: data.step || '…' }))
        }

        if (data.done) {
          clearInterval(intervalRef.current)
          setProgress({ visible: true, width: '100%', label: '✅ Done!' })
          setRunning(false)
          setPipelineStatus({ state: 'done', text: '● Done' })
          setTimeout(() => onComplete(), 800)
        }

        if (data.error) {
          clearInterval(intervalRef.current)
          setError(data.error)
          setRunning(false)
          setPipelineStatus({ state: 'error', text: '● Error' })
        }
      } catch (_) {}
    }, 1500)
  }

  return (
    <section className="card" id="sec-train">
      <h2 className="section-title">⚙️ Step 1 — Configure & Run Pipeline</h2>
      <p className="section-desc">Enter your parameters and click <strong>Run</strong> to train both models and detect anomalies.</p>

      <div className="form-grid">
        <div className="form-group">
          <label htmlFor="windowSize">
            Window Size <span className="required">*</span>
            <span className="hint">Number of time-steps per window (e.g., 30, 60)</span>
          </label>
          <input id="windowSize" type="number" min="1" placeholder="Enter window size" required />
        </div>

        <div className="form-group">
          <label htmlFor="epochs">
            Training Epochs <span className="required">*</span>
            <span className="hint">How many training cycles (e.g., 20, 50)</span>
          </label>
          <input id="epochs" type="number" min="1" placeholder="Enter epochs" required />
        </div>

        <div className="form-group">
          <label htmlFor="batchSize">
            Batch Size
            <span className="hint">Mini-batch size for training (e.g., 64)</span>
          </label>
          <input id="batchSize" type="number" min="1" defaultValue={64} />
        </div>

        <div className="form-group">
          <label htmlFor="modelChoice">
            Select Model <span className="required">*</span>
            <span className="hint">A = Deep MLP (3 layers) · B = Shallow MLP (1 layer) · Both = train both</span>
          </label>
          <select id="modelChoice" defaultValue="both">
            <option value="both">Both (A + B)</option>
            <option value="A">Model A — Deep MLP</option>
            <option value="B">Model B — Shallow MLP</option>
          </select>
        </div>
      </div>

      <div className="run-row">
        <button className="btn-primary" onClick={handleRun} disabled={running}>
          ▶ Run Pipeline
        </button>
        {progress.visible && (
          <div className="progress-wrap">
            <div className="progress-bar">
              <div className="progress-fill" style={{ width: progress.width }} />
            </div>
            <span className="progress-label">{progress.label}</span>
          </div>
        )}
      </div>

      {error && <div className="error-box">⚠ {error}</div>}
    </section>
  )
}
