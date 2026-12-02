# Decodificador de la secuencia de tarjetas (máquina de estados)
#
#   ESPERANDO   -> aparece una tarjeta -> CONFIRMANDO
#   CONFIRMANDO -> si se ve el mismo código CONFIRM_FRAMES seguidos, se guarda
#   RETIRAR     -> hay que dejar de ver tarjetas CLEAR_FRAMES seguidos antes de la siguiente
#                  (así se puede repetir un código en la contraseña)
#   CONCEDIDO   -> los 4 códigos son correctos
#   DENEGADO    -> secuencia incorrecta o se ha tardado demasiado; se reinicia sola


class SequenceDecoder:
    def __init__(self, password, confirm_frames=8, clear_frames=6, timeout=12.0, denied_time=2.5):
        self.password = list(password)
        self.confirm_frames = confirm_frames
        self.clear_frames = clear_frames
        self.timeout = timeout
        self.denied_time = denied_time
        self.reset()

    def reset(self):
        # Olvida todo lo que se había metido
        self.state = "ESPERANDO"
        self.entered = []
        self.candidate = None
        self.count = 0
        self.misses = 0
        self.t_last = 0.0
        self.t_denied = 0.0
        self.reason = ""

    def deny(self, now, reason):
        self.state = "DENEGADO"
        self.t_denied = now
        self.reason = reason

    def update(self, codes, now):
        # codes: códigos vistos en este frame. Devuelve el estado actual.
        if self.state == "CONCEDIDO":
            return self.state

        if self.state == "DENEGADO":
            if now - self.t_denied > self.denied_time:
                self.reset()
            return self.state

        if self.entered and now - self.t_last > self.timeout:
            self.deny(now, "tiempo agotado")
            return self.state

        # Solo nos fiamos si se ve exactamente una tarjeta
        seen = codes[0] if len(codes) == 1 else None

        if self.state == "ESPERANDO":
            if seen is not None:
                self.state = "CONFIRMANDO"
                self.candidate = seen
                self.count = 1
                self.misses = 0

        elif self.state == "CONFIRMANDO":
            if seen == self.candidate:
                self.count += 1
                self.misses = 0
            elif seen is None:
                self.misses += 1            # toleramos algún frame perdido
                if self.misses > 3:
                    self.state = "ESPERANDO"
            else:
                self.candidate = seen        # ha cambiado de tarjeta: empezamos a contar otra vez
                self.count = 1

            if self.count >= self.confirm_frames:
                self.entered.append(self.candidate)
                self.t_last = now
                self.count = 0
                if len(self.entered) < len(self.password):
                    self.state = "RETIRAR"
                    self.clear_count = 0
                elif self.entered == self.password:
                    self.state = "CONCEDIDO"
                else:
                    self.deny(now, "secuencia incorrecta")

        elif self.state == "RETIRAR":
            if len(codes) == 0:
                self.clear_count += 1
                if self.clear_count >= self.clear_frames:
                    self.state = "ESPERANDO"
            else:
                self.clear_count = 0

        return self.state
