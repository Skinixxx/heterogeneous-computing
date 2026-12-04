class Utils:
    
    @staticmethod
    def _make_pairs(size,chunk_size):
        checker = 0
        while checker < size:
            end = min(size, checker+chunk_size)
            yield checker,end
            checker+= chunk_size