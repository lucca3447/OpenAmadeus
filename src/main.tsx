import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { CompanionApp } from './CompanionApp';
import { initDesktopBackendUrl } from './services/backendService';
import './index.css';

const isCompanionWindow =
  typeof window !== 'undefined' && new URLSearchParams(window.location.search).get('floating') === '1';

if (isCompanionWindow) {
  document.documentElement.classList.add('amadeus-floating');
}

void initDesktopBackendUrl().finally(() => {
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      {isCompanionWindow ? <CompanionApp /> : <App />}
    </React.StrictMode>
  );
});
