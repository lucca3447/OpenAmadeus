import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { initDesktopBackendUrl } from './services/backendService';
import './index.css';

void initDesktopBackendUrl().finally(() => {
  ReactDOM.createRoot(document.getElementById('root')!).render(
    <React.StrictMode>
      <App />
    </React.StrictMode>
  );
});
