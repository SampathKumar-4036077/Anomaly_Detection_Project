import { useState } from 'react'
import './App.css'
import Header from './components/Header'
import PipelineForm from './components/PipelineForm'
import LiveScore from './components/LiveScore'
import ShapExplainer from './components/ShapExplainer'
import ModelComparison from './components/ModelComparison'

export default function App() {
  const [pipelineStatus, setPipelineStatus] = useState({ state: 'idle', text: '● Idle' })
  const [resultsReady, setResultsReady] = useState(false)

  return (
    <div className="app">
      <Header status={pipelineStatus} />

      <main className="main-content">
        <PipelineForm
          setPipelineStatus={setPipelineStatus}
          onComplete={() => setResultsReady(prev => !prev)}
        />

        <LiveScore refreshTrigger={resultsReady} />

        <ShapExplainer />

        <ModelComparison refreshTrigger={resultsReady} />
      </main>

      <footer className="footer">
        <p>Anomaly Detection · MLP Autoencoder · TEP Dataset · Python + PyTorch + Flask + React</p>
      </footer>
    </div>
  )
}
