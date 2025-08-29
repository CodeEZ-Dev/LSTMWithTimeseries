import { useState, useEffect } from 'react'
import dynamic from 'next/dynamic'
import axios from 'axios'
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  Title,
  Tooltip,
  Legend,
} from 'chart.js'

// Dynamically import the Line component to avoid SSR issues with Chart.js
const Line = dynamic(() => import('react-chartjs-2').then((mod) => mod.Line), { ssr: false })

export default function Home() {
  const [years, setYears] = useState(1)
  const [loading, setLoading] = useState(false)
  const [data, setData] = useState(null)
  const [chartData, setChartData] = useState(null)
  const [chartLoading, setChartLoading] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setLoading(true)
    try {
      // The API expects horizon in years for this setup; send units: 'years'
      const horizonYears = Math.max(1, Math.round(years))
      const res = await axios.post('http://127.0.0.1:8000/forecast', { horizon: horizonYears, units: 'years' })
      setData(res.data)
      // prepare chart data but downsample if very large to speed up rendering
      let dates = res.data.dates
      let forecasts = res.data.forecasts
      const maxPoints = 600
      if (forecasts.length > maxPoints) {
        const step = Math.ceil(forecasts.length / maxPoints)
        const sampledDates = []
        const sampledForecasts = []
        for (let i = 0; i < forecasts.length; i += step) {
          sampledDates.push(dates[i])
          sampledForecasts.push(forecasts[i])
        }
        dates = sampledDates
        forecasts = sampledForecasts
      }

      const prepared = {
        labels: dates,
        datasets: [
          {
            label: 'Forecast',
            data: forecasts,
            borderColor: 'rgba(75,192,192,1)',
            backgroundColor: 'rgba(75,192,192,0.2)',
            tension: 0.2,
          },
        ],
      }

      // show spinner for a short moment while chart initializes
      setChartLoading(true)
      setTimeout(() => {
        setChartData(prepared)
        setChartLoading(false)
      }, 150)
    } catch (err) {
      console.error(err)
      alert('Error fetching forecast. Make sure the API server is running.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    // Register Chart components only on client
    ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend)
  }, [])

  // chartData is prepared and possibly downsampled for performance

  return (
    <div className="app-root">
      <div className="app-card">
        <header className="app-header">
          <h1>Microsoft Stock Forecasting</h1>
          <p className="subtitle">Enter years to forecast future closing prices</p>
        </header>

        <form onSubmit={handleSubmit} className="controls">
          <label className="label-inline">
              Years
              <input
                className="input-number"
                type="number"
                value={years}
                min={1}
                step={1}
                onChange={(e) => {
                  // enforce integer years only
                  const v = parseInt(e.target.value, 10)
                  setYears(Number.isNaN(v) ? 1 : Math.max(1, v))
                }}
                onBlur={(e) => {
                  // ensure the displayed value is integer
                  const v = parseInt(e.target.value, 10)
                  setYears(Number.isNaN(v) ? 1 : Math.max(1, v))
                }}
              />
            </label>

          <button className="btn-primary" type="submit" disabled={loading}>
            {loading ? 'Loading...' : 'Forecast'}
          </button>
        </form>

        {data && (
          <section className="chart-area">
            <h2 className="chart-title">Forecast for {years} year(s)</h2>
            <div className="chart-wrapper">
              {chartLoading && <div className="spinner" />}
              {!chartLoading && chartData && <Line data={chartData} />}
            </div>
          </section>
        )}
      </div>
    </div>
  )
}
