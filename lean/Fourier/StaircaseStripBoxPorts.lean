import Fourier.StaircaseStripBoxCell

/-!
# Sharing the corner table and clean workspace among all letters

The word occupies the prefix that the strip circuit already writes.
The common data, clean scratch and a bank of box pairs are spectators
of strip emission.
-/

namespace Fourier.Staircase.Peel.Box.Array
open CliffordT CliffordT.Boolean

variable {h w m n k : ℕ}
abbrev width (n k h w m : ℕ) := h*w+(n+k+h*m)

def name (i : Fin h) (j : Fin w) := finProdFinEquiv (i,j)

theorem name_inj (i : Fin h) : Function.Injective (name (w := w) i) :=
  fun _ _ e => (Prod.mk.inj (finProdFinEquiv.injective e)).2

def route (n k w m : ℕ) (i : Fin h) : Fin (n+w+k+m) → Fin (width n k h w m) :=
  Fin.addCases
    (Fin.addCases
      (Fin.addCases (fun j => Fin.natAdd (h*w) ((j.castAdd k).castAdd (h*m)))
        (fun j => (name i j).castAdd (n+k+h*m)))
      (fun j => Fin.natAdd (h*w) ((Fin.natAdd n j).castAdd (h*m))))
    (fun j => Fin.natAdd (h*w) (Fin.natAdd (n+k) (name i j)))

theorem blocks (j : Fin (n+w+k+m)) :
    (∃ a : Fin n, j = ((a.castAdd w).castAdd k).castAdd m) ∨
    (∃ a : Fin w, j = ((Fin.natAdd n a).castAdd k).castAdd m) ∨
    (∃ a : Fin k, j = (Fin.natAdd (n+w) a).castAdd m) ∨
    (∃ a : Fin m, j = Fin.natAdd (n+w+k) a) := by
  cases j using Fin.addCases with
  | right a => exact .inr (.inr (.inr ⟨a,rfl⟩))
  | left j =>
    cases j using Fin.addCases with
    | right a => exact .inr (.inr (.inl ⟨a,rfl⟩))
    | left j =>
      cases j using Fin.addCases with
      | left a => exact .inl ⟨a,rfl⟩
      | right a => exact .inr (.inl ⟨a,rfl⟩)

theorem route_inj (i : Fin h) : Function.Injective (route n k w m i) := by
  intro a b eq
  rcases blocks a with ⟨a,rfl⟩|⟨a,rfl⟩|⟨a,rfl⟩|⟨a,rfl⟩ <;>
    rcases blocks b with ⟨b,rfl⟩|⟨b,rfl⟩|⟨b,rfl⟩|⟨b,rfl⟩
  all_goals simp only [route,Fin.addCases_left,Fin.addCases_right] at eq
  all_goals first
    | exact congrArg (Fin.natAdd (n+w+k))
        (name_inj i (Fin.natAdd_injective _ _ (Fin.natAdd_injective _ _ eq)))
    | exact congrArg (fun u => ((Fin.natAdd n u).castAdd k).castAdd m)
        (name_inj i (Fin.castAdd_injective _ _ eq))
    | simp only [Fin.ext_iff,Fin.val_castAdd,Fin.val_natAdd] at eq ⊢; omega

def slot (n k w m : ℕ) (i : Fin h) : Fin (n+w+k+m) ↪ Fin (width n k h w m) :=
  ⟨route n k w m i,route_inj i⟩

def state (k : ℕ) (x : Bits n) (u : Fin h → Bits w) (v : Fin h → Bits m) :=
  Fin.append (Bank.flatten u) (Bank.state k x v)

theorem slice (x : Bits n) (u : Fin h → Bits w) (v : Fin h → Bits m) (i : Fin h) :
    state k x u v ∘ slot n k w m i = layout k (Fin.append x (u i)) (v i) := by
  funext j
  change state k x u v (route n k w m i j) = _
  cases j using Fin.addCases with
  | right j =>
    simp only [route,Fin.addCases_right,state,Fin.append_right,name,Bank.state_right,last]
  | left j =>
    cases j using Fin.addCases with
    | right j =>
      simp only [route,Fin.addCases_left,Fin.addCases_right,state,Fin.append_right,Bank.state,second]
    | left j =>
      cases j using Fin.addCases <;>
        simp only [route,Fin.addCases_left,Fin.addCases_right,state,Fin.append_right,Fin.append_left,
          Bank.state,first,name,Bank.flatten_at]

theorem outside (x : Bits n) (u u' : Fin h → Bits w) (v v' : Fin h → Bits m) (i : Fin h)
    (a : ∀ j ≠ i, u j = u' j) (b : ∀ j ≠ i, v j = v' j) :
    SameOutside (slot n k w m i) (state k x u v) (state k x u' v') := by
  intro j hj
  cases j using Fin.addCases with
  | left j =>
    obtain ⟨⟨s,t⟩,rfl⟩ := finProdFinEquiv.surjective j
    have ne : s ≠ i := by
      rintro rfl
      refine hj ⟨((Fin.natAdd n t).castAdd k).castAdd m,?_⟩
      simp only [slot,Function.Embedding.coeFn_mk,route,Fin.addCases_left,Fin.addCases_right,name]
    rw [state,state,Fin.append_left,Fin.append_left,Bank.flatten_at,Bank.flatten_at,a _ ne]
  | right j =>
    rw [state,state,Fin.append_right,Fin.append_right]
    cases j using Fin.addCases with
    | left j => rw [Bank.state_left,Bank.state_left]
    | right j =>
      obtain ⟨⟨s,t⟩,rfl⟩ := finProdFinEquiv.surjective j
      have ne : s ≠ i := by
        rintro rfl
        refine hj ⟨Fin.natAdd (n+w+k) t,?_⟩
        simp only [slot,Function.Embedding.coeFn_mk,route,Fin.addCases_right,name]
      rw [Bank.state_right,Bank.state_right,b _ ne]

end Fourier.Staircase.Peel.Box.Array
