import Fourier.StaircaseStripRecord

/-!
# The public unsorted input format

The slot number resolves to a line and a choice of endpoint independently
of the contents. In an exhausted line both entries must be entirely zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Pack
open CliffordT Fmm Fmm.Shared Fmm.Integer FiniteExterior

variable {r : ℕ} {a : Plan}

def number (p : Fin r × Bool) := 2*p.1.val + if p.2 then 2 else 1

theorem unique : Function.Injective (number (r := r)) := by
  rintro ⟨i,s⟩ ⟨j,t⟩ h
  cases s <;> cases t <;> simp [number] at h ⊢ <;> omega

def field (r j : ℕ) : Option (Fin r × Bool) := Function.extend number some (fun _ => none) j

theorem select (i : Fin r) (s : Bool) : field r (number (i,s)) = some (i,s) :=
  unique.extend_apply _ _ _

theorem hit (i : Fin r) (s : Bool) (j : ℕ) (h : field r j = some (i,s)) :
    number (i,s) = j := by
  by_cases e : j ∈ Set.range (number (r := r))
  · obtain ⟨⟨l,t⟩,rfl⟩ := e
    rw [select] at h
    exact congrArg number (Option.some.inj h).symm
  · rw [field,Function.extend_apply' _ _ _ e] at h
    contradiction

theorem first : field r 0 = none := by
  apply Function.extend_apply'
  rintro ⟨⟨i,s⟩,e⟩
  cases s <;> simp [number] at e

def blank (a : Plan) := Raw.pack a 0 0

variable (D : Stock a r)

def pair (j : Fin r) (h : Bool) :=
  if D.lines.lo j < D.lines.hi j then
    Raw.pack (plan a) ((if h then D.lines.hi j else D.lines.lo j)+2^a.d)
      (if h then -1 else 1)
  else blank (plan a)

def payload (j : ℕ) : Bits (Raw.size (plan a)) :=
  match field r j with
  | none => Raw.pack (plan a) 0 (if j = 0 then -1 else 0)
  | some (i,h) => pair D i h

theorem on_slot (t : Option D.lines.Active ⊕ D.lines.Active) :
    Raw.entries (enlarged (D.lines.square a D.fits) D.room) D.slots (D.slots t) =
      payload D (D.slots t).val := by
  rw [Raw.entries,Raw.point_active,Raw.charge_active]
  rcases t with (_|i)|i
  · change Raw.pack (plan a) 0 (-1) = payload D 0
    rw [payload,first,if_pos rfl]
  · change Raw.pack (plan a) (D.lines.hi i.val+2^a.d) (-1) =
      payload D (number (i.val,true))
    rw [payload,select]
    simp [pair,i.property]
  · change Raw.pack (plan a) (D.lines.lo i.val+2^a.d) 1 =
      payload D (number (i.val,false))
    rw [payload,select]
    simp [pair,i.property]

theorem off_slot (j : Fin (2^height (plan a))) (out : j ∉ Set.range D.slots) :
    payload D j.val = blank (plan a) := by
  rw [payload]
  cases e : field r j.val with
  | none =>
    have ne : j.val ≠ 0 := fun h => out ⟨.inl none,Fin.ext h.symm⟩
    exact congrArg (Raw.pack (plan a) 0) (if_neg ne)
  | some p =>
    obtain ⟨i,h⟩ := p
    have eq := hit i h _ e
    have dead : ¬D.lines.lo i < D.lines.hi i := by
      intro hi
      cases h
      · exact out ⟨.inr ⟨i,hi⟩,Fin.ext eq⟩
      · exact out ⟨.inl (some ⟨i,hi⟩),Fin.ext eq⟩
    exact if_neg dead

def bank (j : Fin (2^height (plan a))) := payload D j.val

theorem agree : D.raw = Boolean.Bank.flatten (bank D) := by
  have h : Raw.entries (enlarged (D.lines.square a D.fits) D.room) D.slots = bank D := by
    funext j
    by_cases hj : j ∈ Set.range D.slots
    · obtain ⟨i,rfl⟩ := hj
      exact on_slot D i
    · rw [bank,off_slot _ _ hj,Raw.entries,Raw.points,Raw.charges,
        Function.extend_apply' _ _ _ hj,Function.extend_apply' _ _ _ hj]
      rfl
  rw [Stock.raw,Raw.input,h]
  rfl

end Fourier.Staircase.Peel.Pack
