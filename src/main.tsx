import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { FloatingCompanionApp } from './components/FloatingCompanionApp';
import './index.css';

const isCompanionWindow =
  typeof window !== 'undefined' &&
  new URLSearchParams(window.location.search).get('mode') === 'companion';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    {isCompanionWindow ? <FloatingCompanionApp /> : <App />}
  </React.StrictMode>,
);
