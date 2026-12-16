import Fourier.RibbonCircuit
import Fourier.Prefix

/-!
# A signed ribbon inside an arbitrary ambient tableau

Separate the path following the two runs. Each slice transforms with
the same two characters on its shorter prefix. Both orders use the
same exterior circuit, in opposite directions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Carrier.Circuit Strip
variable {n k a t : ℕ} {B : Shape (n+k)} {A : Shape n}

theorem put_prefix (fit : a+t ≤ n) (g : GroupN t) (k : ℕ) :
    Benes.put a (fit.trans (Nat.le_add_right n k)) g =
      Prefix.embed (Benes.put a fit g) k := by
  apply Equiv.ext
  intro r
  by_cases late : n ≤ r.val
  · rw [Prefix.embed_suffix _ r late,Benes.put_outside _ _ _ (by omega)]
  let u : Fin n := ⟨r.val,by omega⟩
  rw [show r = u.castAdd k from Fin.ext rfl,Prefix.embed_cast]
  by_cases out : u.val < a ∨ a+t ≤ u.val
  · rw [Benes.put_outside _ _ (u.castAdd k) out,Benes.put_outside fit _ u out]
  let j : Fin t := ⟨u.val-a,by omega⟩
  have eq : u.val = a+j.val := (Nat.add_sub_of_le (by omega : a ≤ u.val)).symm
  apply Fin.ext
  rw [Benes.put_inside _ _ (u.castAdd k) j eq,Fin.val_castAdd,Benes.put_inside fit _ u j eq]

def slice (r : Prefix.Path A k B) (v : Tableau B → ℂ) (T : Tableau A) := v (r.attach T)

theorem slice_action (r : Prefix.Path A k B) (v : Tableau B → ℂ)
    (fit : a+t ≤ n) (g : GroupN t) :
    slice r (young B (Benes.put a (fit.trans (Nat.le_add_right n k)) g) v) =
      young A (Benes.put a fit g) (slice r v) := by
  rw [put_prefix]
  funext T
  exact Prefix.amplitude v r T _

end Fourier.Primary

namespace Fourier.DiagramWindow.Ribbon
open Contents Young Young.Cut.Panel Secondary Strip Carrier.Circuit Primary

variable {m h k n N l : ℕ} {d e : Orientation}

def forwardAt (eq : n = m+k+h) (B : Shape n) : (Tableau B → ℂ) → Tableau B → ℂ := by
  subst n
  exact forward m h k B

def backwardAt (eq : n = m+h+k) (B : Shape n) : (Tableau B → ℂ) → Tableau B → ℂ := by
  subst n
  exact backward m k h B

def terminal (m h k : ℕ) (eq : n = m+(h+k)) (B : Shape n) :
    Orientation → (Tableau B → ℂ) → Tableau B → ℂ
  | .vertical => forwardAt (m := m) (h := h) (k := k) (by omega) B
  | .horizontal => backwardAt (m := m) (h := h) (k := k) (by omega) B

variable {B : Shape n} {z : Tableau B → ℂ}

theorem terminal_exact (eq : n = m+(h+k)) (ne : d ≠ e)
    (first : SignedAt (young B) m h d z) (second : SignedAt (young B) (m+h) k e z) :
    terminal m h k eq B d z = young B (Benes.put m eq.ge (Young.Cut.exchange h k)) z := by
  cases d <;> cases e <;> first | contradiction | skip
  · have size : n = m+k+h := by omega
    cases size
    rw [terminal]
    exact (forward_exact first second).trans (by rw [exchange_embed];rfl)
  · have size : n = m+h+k := by omega
    cases size
    rw [terminal]
    exact (backward_exact first second).trans (by rw [inverse_exchange])

variable {C : Shape (n+l)} {v : Tableau C → ℂ}

theorem signed_slice (p : Prefix.Path B l C)
    (fit : m+h ≤ n) (char : SignedAt (young C) m h d v) :
    SignedAt (young B) m h d (slice p v) := by
  obtain ⟨_,sig⟩ := char
  refine ⟨fit,fun g => ?_⟩
  rw [← slice_action,sig]
  rfl

def onPrefix (m h k : ℕ) (eq : n = m+(h+k)) (C : Shape (n+l)) (d : Orientation)
    (v : Tableau C → ℂ) (T : Tableau C) :=
  let r := (Prefix.basis n l C).symm T
  terminal m h k eq r.1 d (slice r.2.1 v) r.2.2

theorem onPrefix_exact (eq : n = m+(h+k)) (ne : d ≠ e)
    (first : SignedAt (young C) m h d v) (second : SignedAt (young C) (m+h) k e v) :
    onPrefix m h k eq C d v =
      young C (Benes.put m (eq.ge.trans (Nat.le_add_right n l)) (Young.Cut.exchange h k)) v := by
  funext T
  obtain ⟨⟨A,r,U⟩,rfl⟩ := (Prefix.basis n l C).surjective T
  rw [onPrefix,Equiv.symm_apply_apply]
  have law := terminal_exact eq ne (signed_slice r (by omega) first) (signed_slice r (by omega) second)
  exact congrFun (law.trans (slice_action r v eq.ge (Young.Cut.exchange h k)).symm) U

def localAt (eq : m+(h+k)+l = N) (A : Shape N) (d : Orientation) :
    (Tableau A → ℂ) → Tableau A → ℂ := by
  subst N
  exact onPrefix m h k (l := l) rfl A d

def circuit (m h k : ℕ) (fit : m+(h+k) ≤ n) (B : Shape n) (d : Orientation) :=
  localAt (Nat.add_sub_of_le fit) B d

theorem localAt_exact (eq : m+(h+k)+l = n) (fit : m+(h+k) ≤ n) (ne : d ≠ e)
    (first : SignedAt (young B) m h d z) (second : SignedAt (young B) (m+h) k e z) :
    localAt eq B d z = young B (Benes.put m fit (Young.Cut.exchange h k)) z := by
  subst n
  exact onPrefix_exact rfl ne first second

theorem circuit_exact (fit : m+(h+k) ≤ n) (ne : d ≠ e)
    (first : SignedAt (young B) m h d z) (second : SignedAt (young B) (m+h) k e z) :
    circuit m h k fit B d z = young B (Benes.put m fit (Young.Cut.exchange h k)) z := by
  exact localAt_exact (Nat.add_sub_of_le fit) fit ne first second

end Fourier.DiagramWindow.Ribbon
