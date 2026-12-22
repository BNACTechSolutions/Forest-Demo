/**
 * PM2 ecosystem for Forest-Demo edge ingest + BioCLIP AI.
 * Secrets/config come from backend/.env and ../.env via dotenv.
 *
 * Start / reload:
 *   pm2 start ecosystem.config.cjs
 *   pm2 reload ecosystem.config.cjs --update-env
 */
module.exports = {
  apps: [
    {
      name: 'camera-backend',
      script: 'server.js',
      cwd: '/root/Forest-Demo/backend',
      instances: 1,
      exec_mode: 'fork',
      watch: false,
      max_memory_restart: '512M',
      env: {
        NODE_ENV: 'production',
        PORT: 3003,
      },
    },
    {
      name: 'bioclip-api',
      cwd: '/root/Forest-Demo',
      script: '/root/Forest-Demo/venv/bin/python',
      args: '-m uvicorn bioclip_server:app --host 0.0.0.0 --port 3002 --workers 1',
      interpreter: 'none',
      watch: false,
      max_memory_restart: '2G',
      env: {
        NODE_ENV: 'production',
      },
    },
  ],
};
