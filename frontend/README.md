# Stock Forecast Frontend (Next.js)

This is a minimal Next.js frontend that calls the FastAPI forecast endpoint at `http://127.0.0.1:8000/forecast`.

Requirements
- Node.js 18+ and npm or yarn

Install and run

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:3000 in your browser. Enter years and click Forecast. The frontend converts years to business days (~252 trading days per year) and calls the API.
