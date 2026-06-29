export default function Header({ status }) {
  return (
    <header className="header">
      <div className="header-inner">
        <div className="header-title">
          <span className="header-icon">🏭</span>
          <div>
            <h1>Anomaly Detection System</h1>
            <p className="header-sub">MLP Windowed Autoencoder · TEP Industrial Sensor Dataset</p>
          </div>
        </div>
        <div className={`status-pill ${status.state}`}>{status.text}</div>
      </div>
    </header>
  )
}
