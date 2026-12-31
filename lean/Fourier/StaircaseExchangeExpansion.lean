import Fourier.StaircaseExchangeFragment

/-!
# Large-width B expansion

The remaining machine obligations concern the emitted fragments,
their local gate prices, their generation time and their layout.
No recursive implementation is assumed. The proof below supplies
the chronological child budget, the approximation slot count and
the exchange row of both resource tables.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget

variable {η : Type} {N q p t w b m x g s u r h : ℕ}
    {P : Machine.Program} {req : Requests N q} {A B : Point N q}
    {o : Program η q b m}

def localRates (g s u r : ℕ) := rates (expansion*g) s (expansion*u) r 4

theorem Program.bill (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (pos : 0 < g)
    (cells : o.Cells x (g*(sizeBits N+p)^7))
    (space : h ≤ records b m*(s*(sizeBits N+p)^6))
    (time : t ≤ units b m*(expansion*u*(sizeBits N+p)^r)) :
    LocalCost (localRates g s u r) N p (call b m) o.word.length t h := by
  have hp : 0 < sizeBits N+p := by unfold sizeBits;omega
  have bound := Program.synced hx big wide cells (by positivity)
  rw [← Nat.mul_assoc expansion g] at bound
  have weight := unit_bound big wide dense
  exact ⟨price bound weight,price time weight,price space (record_bound big wide)⟩

theorem Program.expansion_of_pieces (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (cap : b ≤ N) (pos : 0 < g)
    (cells : o.Cells x (g*(sizeBits N+p)^7))
    (space : h ≤ records b m*(s*(sizeBits N+p)^6))
    (time : t ≤ units b m*(expansion*u*(sizeBits N+p)^r))
    (pieces : Runs P req p ((N+1)^4) A B (o.tape x) t w) :
    Expansion P (localRates g s u r) req p (call b m) A B (h+w) := by
  have body := pieces.body
  rw [o.tape_words] at body
  exact ⟨_,_,_,h,_,(N+1)^4,w,o.tape_kids hx big wide dense cells,
    Program.bill hx big wide dense pos cells space time,rfl,
    Program.tape_bound hx big wide dense cells cap,
    Nat.one_le_pow _ _ (by omega),le_rfl,body⟩

end Fourier.Staircase.Exchange.Budget
