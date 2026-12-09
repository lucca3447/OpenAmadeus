import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { initDesktopBackendUrl } from './services/backendService';
import { onDesktopEvent } from './services/desktopBridge';
import './index.css';

if (typeof window !== 'undefined') {
  const params = new URLSearchParams(window.location.search);
  if (params.get('floating') === '1') {
    document.documentElement.classList.add('amadeus-floating');
  }
  onDesktopEvent<boolean>('amadeus://floating-mode', (enabled) => {
    document.documentElement.classList.toggle('amadeus-floating', Boolean(enabled));
  });
}

void initDesktopBackendUrl().finally(() => {
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>
  );
});
