import Fourier.StaircaseRoutingCompiled
import Fourier.StaircaseCauchyControl

/-!
# A stationary workspace beside the moving record bank

The processor can use arbitrary work wires at each leaf. Only the
records participate in the gather permutations. During routing the
processor can retain data entangled with the moving records.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Routing.Resident
open CliffordT

variable {n t m r w l q k : ℕ}

def plus (w : ℕ) (f : Fin l ↪ Fin m) : Fin (l+w) ↪ Fin (m+w) where
  toFun := Fin.addCases (fun i => (f i).castAdd w) (Fin.natAdd m)
  inj' := by
    intro i j h
    cases i using Fin.addCases <;> cases j using Fin.addCases <;>
      simp only [Fin.addCases_left,Fin.addCases_right,Fin.ext_iff,Fin.val_castAdd,
        Fin.val_natAdd] at h ⊢
    · exact congrArg Fin.val (f.injective (Fin.ext h))
    all_goals omega

@[simp] theorem plus_left (f : Fin l ↪ Fin m) (i : Fin l) :
    plus w f (i.castAdd w) = (f i).castAdd w := by simp [plus]

@[simp] theorem plus_right (f : Fin l ↪ Fin m) (i : Fin w) :
    plus w f (i.natAdd l) = i.natAdd m := by simp [plus]

def ports (r w : ℕ) (a : Fin l ↪ Fin m) : Fin (l*r+w) ↪ Fin (m*r+w) :=
  plus w (((finProdFinEquiv.symm.trans (Equiv.refl _)).toEmbedding.trans
    (Function.Embedding.prodMap a (Function.Embedding.refl (Fin r)))).trans
      finProdFinEquiv.toEmbedding)

@[simp] theorem ports_left (a : Fin l ↪ Fin m) (i : Fin l) (j : Fin r) :
    ports r w a ((finProdFinEquiv (i,j)).castAdd w) =
      (finProdFinEquiv (a i,j)).castAdd w := by simp [ports]

@[simp] theorem ports_right (a : Fin l ↪ Fin m) (i : Fin w) :
    ports r w a (i.natAdd (l*r)) = i.natAdd (m*r) := by simp [ports]

def pin (t r w : ℕ) (a : Fin l ↪ Fin m) := plus w (wires t r a)

theorem pin_comp (t r w : ℕ) (a : Fin l ↪ Fin m) (b : Fin m ↪ Fin k) :
    (ports r w a).trans (pin t r w b) = pin t r w (a.trans b) := by
  ext i
  cases i using Fin.addCases with
  | left i =>
    obtain ⟨⟨i,j⟩,rfl⟩ := finProdFinEquiv.surjective i
    simp [pin]
  | right i => simp [pin]

def records (φ : Equiv.Perm (Fin m)) (u : Bits (m*r+w)) (i : ℕ) (j : Fin r) :=
  if h : i < m then u ((finProdFinEquiv (φ ⟨i,h⟩,j)).castAdd w) else false

def device (u : Bits (m*r+w)) : Bits w := fun j => u (j.natAdd (m*r))

def fixed (t : ℕ) (x : Bits n) (φ : Equiv.Perm (Fin m)) (u : Bits (m*r+w)) :
    Bits (n+t+m*r+w) :=
  Fin.append (image m t x (records (r := r) (w := w) φ u)) (device (m := m) (r := r) u)

theorem restrict (t : ℕ) (x : Bits n) (φ : Equiv.Perm (Fin m)) (u : Bits (m*r+w)) :
    fixed t x φ u ∘ pin (n+t) r w φ.symm.toEmbedding = u := by
  funext j
  cases j using Fin.addCases with
  | left j =>
    obtain ⟨⟨i,j⟩,rfl⟩ := finProdFinEquiv.surjective j
    simp [pin,fixed,payload,records]
  | right j => simp [pin,fixed,device]

theorem outside (t : ℕ) (x : Bits n) (φ : Equiv.Perm (Fin m)) (u v : Bits (m*r+w)) :
    SameOutside (pin (n+t) r w φ.symm.toEmbedding) (fixed t x φ u) (fixed t x φ v) := by
  intro j off
  cases j using Fin.addCases with
  | right j => exact (off ⟨j.natAdd (m*r),by simp [pin]⟩).elim
  | left j =>
    cases j using Fin.addCases with
    | left i =>
      rw [fixed,fixed,Fin.append_left,Fin.append_left]
      exact Boolean.layout_below _ _ _ _ i.isLt
    | right j =>
      obtain ⟨⟨i,j⟩,rfl⟩ := finProdFinEquiv.surjective j
      exact (off ⟨(finProdFinEquiv (φ i,j)).castAdd w,by simp [pin,port]⟩).elim

def code (t r w : ℕ) (x : Bits n) (φ : Equiv.Perm (Fin m)) :
    Bits (m*r+w) ↪ Bits (n+t+m*r+w) where
  toFun := fixed t x φ
  inj' := fun a b h => (restrict t x φ a).symm.trans <| h ▸ restrict t x φ b

end Fourier.Staircase.Routing.Resident
