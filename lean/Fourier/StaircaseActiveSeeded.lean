import Fourier.StaircaseActiveSeed

/-!
# Both exposed frontier states of a seeded virtual tie

Each label specifies an arbitrary earlier filling, a pair of words
and a pair of endpoint coordinates. At entry and exit we measure
the same seed, on the input and on the Young action respectively.
Neither description of these states contains a compressed central
matrix element or a circuit approximation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Seed
open CliffordT

variable {ι : Type} [Fintype ι] {m b q x d N p r u : ℕ}

def family (s : ι → Seed m b q x) := fun i => (s i).tie

abbrev Input (s : ι → Seed m b q x) := ∀ i, (s i).Amplitudes

def load (s : ι → Seed m b q x) (f : Input s) : Data (family s) :=
  fun i => (s i).read (f i)

def source (N p r u : ℕ) (z : ι ↪ Bits d) (s : ι → Seed m b q x) (f : Input s) :=
  let V := incoming (family s)
  output N p r u z (panels V) (after V (fun i => (s i).enter (f i)))

def target (N p r u : ℕ) (z : ι ↪ Bits d) (s : ι → Seed m b q x) (f : Input s) :=
  let V := outgoing (family s)
  output N p r u z (panels V) (after V (fun i => (s i).leave (f i)))

variable (z : ι ↪ Bits d) (s : ι → Seed m b q x) (f : Input s)

theorem at_source :
    source N p r u z s f = entry N p r u z (family s) (load s f) := by
  unfold entry
  change _ = output _ _ _ _ _ _ (transform _ _)
  rw [ready]
  exact congrArg (fun v => output N p r u z _ (after (incoming (family s)) v))
    (funext fun i => ((s i).read_exact (f i)).symm)

theorem at_target (hx : x ≤ b) (big : M ≤ b) (valid : ∀ i, (s i).Valid (f i)) :
    target N p r u z s f = exit N p r u z (family s) b x (load s f) := by
  unfold exit
  change _ = output _ _ _ _ _ _ (transform _ _)
  rw [ready]
  exact congrArg (fun v => output N p r u z _ (after (outgoing (family s)) v))
    (funext fun i => ((s i).emit_exact hx big (valid i)).symm)

def boundary (hx : x ≤ b) (big : M ≤ b)
    {A Z : Point N (total N p r m u d (Exchange.slots b m) q)}
    (decomp : ∀ ψ, ∃ f : Input s, (∀ i, (s i).Valid (f i)) ∧
      A.view ψ = source N p r u z s f ∧ Z.view ψ = target N p r u z s f) :
    Boundary z (family s) b x A Z where
  amplitudes ψ := load s (decomp ψ).choose
  enter ψ := (decomp ψ).choose_spec.2.1.trans (at_source z s _)
  leave ψ := (decomp ψ).choose_spec.2.2.trans
    (at_target z s _ hx big (decomp ψ).choose_spec.1)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Seed
