# Sem passo de build — é HTML/CSS/JS puro, sem bundler, sem framework.
# nginx só serve os arquivos estáticos (e faz proxy de /api/fw/ pro backend
# de firmware); o docker-compose monta ./src por cima em dev pra editar sem
# rebuild.
FROM nginx:alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY src /usr/share/nginx/html
